"""
main.py
-------
Crowd Estimation Pipeline Orchestrator.
Processes images sequentially across dataset density folders using YOLO and OpenCV.
Configured for CPU-only execution and low-RAM edge hardware (Raspberry Pi 3B+).
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

# Add project root to sys.path to allow running both from project root and inside src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import DEFAULT_CONF, DEFAULT_IMGSZ, PersonDetector
from src.image_processor import draw_detections, load_image, save_annotated_image
from src.utils import (
    CATEGORIES,
    collect_dataset_images,
    ensure_directories,
    get_hardware_info,
    get_peak_memory_mb,
    save_results_to_csv,
)


def parse_arguments(argv=None) -> argparse.Namespace:
    """Parse command line arguments for the crowd estimation pipeline."""
    parser = argparse.ArgumentParser(
        description="Crowd Estimation using YOLO and OpenCV (CPU / Raspberry Pi 3B+ ready)."
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=str(PROJECT_ROOT / "dataset"),
        help="Path to the dataset directory containing category subfolders.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "output"),
        help="Path to the output directory where annotations and CSV will be saved.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Model name, .pt weights path, or exported *_ncnn_model directory (default: 'yolov8n.pt').",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF,
        help=f"Confidence threshold for person detection (default: {DEFAULT_CONF}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"Inference input image size in pixels (default: {DEFAULT_IMGSZ} for Pi 3B+; e.g. 320, 416, 640).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "pytorch", "ncnn"],
        default="auto",
        help="Inference backend: 'auto' (prefers NCNN if exported, else PyTorch CPU), 'pytorch', or 'ncnn'.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Compute device for inference ('cpu' enforced for edge compatibility).",
    )
    return parser.parse_args(argv)


def _resolve_model_target(model_arg: str, backend: str) -> str:
    """
    Resolve model weights path cleanly across project models/ folder or direct path.
    If backend is 'auto' or 'ncnn' and an exported *_ncnn_model directory exists
    inside models/, check it when NCNN is eligible.
    """
    raw_path = Path(model_arg)
    if raw_path.exists():
        return str(raw_path)

    models_dir = PROJECT_ROOT / "models"
    if backend in ("auto", "ncnn"):
        ncnn_candidate = models_dir / f"{raw_path.stem}_ncnn_model"
        if (ncnn_candidate / "model.ncnn.param").is_file() and (ncnn_candidate / "model.ncnn.bin").is_file():
            # Only auto-select NCNN if ncnn package can actually be imported
            if backend == "ncnn":
                return str(ncnn_candidate)
            try:
                import ncnn  # noqa: F401
                return str(ncnn_candidate)
            except ImportError:
                pass

    local_model = models_dir / model_arg
    if local_model.exists():
        return str(local_model)

    return model_arg


def run_pipeline(argv=None) -> None:
    """Execute the sequential crowd estimation pipeline over the local dataset."""
    args = parse_arguments(argv)

    dataset_path = Path(args.dataset_dir)
    output_path = Path(args.output_dir)
    hw_info = get_hardware_info()

    print("=" * 68)
    print("         CROWD ESTIMATION PIPELINE (YOLO + OpenCV - CPU)")
    print("=" * 68)
    print(f"Platform          : {hw_info['os']} ({hw_info['architecture']}) | {hw_info['cpu_cores']} CPU cores")
    print(f"Dataset Directory : {dataset_path}")
    print(f"Output Directory  : {output_path}")
    print(f"Model Target      : {args.model}")
    print(f"Image Size        : {args.imgsz}x{args.imgsz}")
    print(f"Confidence Level  : {args.conf}")
    print(f"Backend Selection : {args.backend}")
    print(f"Inference Device  : {args.device}")
    print("=" * 68)

    # Step 1: Ensure custom output & standard directory structure exists
    ensure_directories(PROJECT_ROOT, dataset_dir=dataset_path, output_dir=output_path)

    # Step 2: Initialize person detector ONCE on CPU
    t_load_start = time.perf_counter()
    try:
        model_target = _resolve_model_target(args.model, args.backend)
        detector = PersonDetector(
            model_name_or_path=model_target,
            conf_threshold=args.conf,
            device=args.device,
            imgsz=args.imgsz,
            backend=args.backend,
        )
    except Exception as e:
        print(f"[Error] Failed to initialize detector: {e}")
        sys.exit(1)
    model_load_time = time.perf_counter() - t_load_start
    print(f"[Detector] Ready ({detector.active_backend} backend) in {model_load_time:.4f} s.")

    # Step 3: Discover images from all density folders
    image_items = collect_dataset_images(dataset_path)

    if not image_items:
        print("\n[Notice] No supported images (JPG, JPEG, PNG) found in dataset folders:")
        for cat in CATEGORIES:
            print(f"  - {dataset_path / cat}")
        print("\nPlease add test images into these folders and run the script again.\n")
        return

    total_discovered = len(image_items)
    print(f"\nFound {total_discovered} image(s) to process across density folders.\n")

    results_records = []
    annotation_times = []
    saving_times = []
    total_start = time.perf_counter()

    # Step 4: Process images sequentially (one at a time) for 1 GB RAM safety
    for idx, (image_path, category) in enumerate(image_items, start=1):
        filename = image_path.name
        img_w, img_h = 0, 0

        # Step 4.1: Load image safely
        image = load_image(image_path)
        if image is None:
            print(f"[{idx}/{total_discovered}] [{category:<14}] {filename:<32} [WARN] Unreadable/corrupt image. Skipping.")
            results_records.append({
                "image_filename": filename,
                "dataset_category": category,
                "detected_person_count": 0,
                "inference_time_seconds": 0.0,
                "image_width": 0,
                "image_height": 0,
                "processing_status": "FAILED_LOAD",
            })
            continue

        img_h, img_w = image.shape[:2]

        # Step 4.2: Run detection on CPU
        try:
            detections, person_count, inference_time = detector.detect(
                image, conf_threshold=args.conf, imgsz=args.imgsz
            )
        except Exception as e:
            print(f"[{idx}/{total_discovered}] [{category:<14}] {filename:<32} [ERROR] Inference failed: {e}. Skipping.")
            results_records.append({
                "image_filename": filename,
                "dataset_category": category,
                "detected_person_count": 0,
                "inference_time_seconds": 0.0,
                "image_width": img_w,
                "image_height": img_h,
                "processing_status": "FAILED_INFERENCE",
            })
            del image
            gc.collect()
            continue

        # Step 4.3: Annotate image with boxes and crowd count, then immediately release raw image
        t_annot_start = time.perf_counter()
        annotated_image = draw_detections(image, detections, person_count)
        annot_time = time.perf_counter() - t_annot_start
        annotation_times.append(annot_time)
        del image

        # Step 4.4: Save annotated image to matching output category folder
        output_file = output_path / category / filename
        t_save_start = time.perf_counter()
        saved = save_annotated_image(annotated_image, output_file)
        save_time = time.perf_counter() - t_save_start
        saving_times.append(save_time)
        del annotated_image

        # Reclaim NumPy / OpenCV buffers cleanly after every image for 1 GB RAM safety
        gc.collect()

        status_tag = "SUCCESS" if saved else "SAVE_ERROR"

        print(
            f"[{idx:2d}/{total_discovered}] [{category:<14}] {filename:<32} "
            f"-> Count: {person_count:3d} | Infer: {inference_time * 1000.0:6.1f} ms | "
            f"Size: {img_w}x{img_h} [{status_tag}]"
        )

        # Record metrics for CSV export
        results_records.append({
            "image_filename": filename,
            "dataset_category": category,
            "detected_person_count": person_count,
            "inference_time_seconds": round(inference_time, 4),
            "image_width": img_w,
            "image_height": img_h,
            "processing_status": status_tag,
        })

    total_elapsed = time.perf_counter() - total_start

    # Step 5: Export results to CSV
    csv_file = output_path / "crowd_estimation_results.csv"
    save_results_to_csv(results_records, csv_file)

    # Step 6: Compute metrics and save benchmark JSON
    successful_records = [r for r in results_records if r["processing_status"] == "SUCCESS"]
    failed_records = [r for r in results_records if r["processing_status"] != "SUCCESS"]

    successful_count = len(successful_records)
    failed_count = len(failed_records)
    total_detections = sum(r["detected_person_count"] for r in successful_records)

    avg_people_per_image = (
        total_detections / successful_count if successful_count > 0 else 0.0
    )
    all_inference_times = [r["inference_time_seconds"] for r in successful_records]
    avg_inference_time = (
        sum(all_inference_times) / successful_count if successful_count > 0 else 0.0
    )

    if all_inference_times:
        warmup_inference_ms = all_inference_times[0] * 1000.0
        steady_state_times = all_inference_times[1:] if len(all_inference_times) > 1 else [all_inference_times[0]]
        steady_state_inference_ms = (sum(steady_state_times) / len(steady_state_times)) * 1000.0
    else:
        warmup_inference_ms = 0.0
        steady_state_inference_ms = 0.0

    avg_annotation_ms = (sum(annotation_times) / len(annotation_times) * 1000.0) if annotation_times else 0.0
    avg_save_ms = (sum(saving_times) / len(saving_times) * 1000.0) if saving_times else 0.0
    peak_ram_mb = get_peak_memory_mb()

    benchmark_data = {
        "hardware_platform": f"{hw_info['os']} ({hw_info['architecture']})",
        "cpu_cores": hw_info["cpu_cores"],
        "backend_used": detector.active_backend,
        "model_name": str(args.model),
        "image_size": int(args.imgsz),
        "conf_threshold": float(args.conf),
        "images_discovered": total_discovered,
        "images_processed": successful_count,
        "images_failed": failed_count,
        "model_loading_seconds": round(model_load_time, 4),
        "warmup_inference_ms": round(warmup_inference_ms, 1),
        "steady_state_inference_ms": round(steady_state_inference_ms, 1),
        "avg_inference_ms": round(avg_inference_time * 1000.0, 1),
        "avg_annotation_ms": round(avg_annotation_ms, 1),
        "avg_save_ms": round(avg_save_ms, 1),
        "total_pipeline_seconds": round(total_elapsed, 2),
        "peak_ram_mb": peak_ram_mb,
    }
    benchmark_file = output_path / "performance_benchmark.json"
    benchmark_file.write_text(json.dumps(benchmark_data, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("                     DATASET PROCESSING SUMMARY")
    print("=" * 70)
    print(f"Total Images Discovered          : {total_discovered}")
    print(f"Successfully Processed Images    : {successful_count}")
    print(f"Failed Images                    : {failed_count}")
    print(f"Total Detected People (Sum)      : {total_detections}")
    print(f"Average Detected People / Image  : {avg_people_per_image:.2f}")
    print(f"Average Inference Time (All)     : {avg_inference_time * 1000.0:.1f} ms ({avg_inference_time:.4f} s)")
    print(f"Total Pipeline Elapsed Time      : {total_elapsed:.2f} s")
    print("-" * 70)
    print(f"PERFORMANCE BENCHMARKING ({benchmark_data['hardware_platform']} | {detector.active_backend.upper()}):")
    print(f"  - Image Resolution             : {args.imgsz}x{args.imgsz}")
    print(f"  - Confidence Threshold         : {args.conf}")
    print(f"  - Model Loading Time           : {model_load_time:.4f} s")
    print(f"  - First-Image Warm-Up Latency  : {warmup_inference_ms:.1f} ms")
    print(f"  - Steady-State Average Latency : {steady_state_inference_ms:.1f} ms")
    print(f"  - OpenCV Annotation Time (Avg) : {avg_annotation_ms:.1f} ms")
    print(f"  - Image Saving Time (Avg)      : {avg_save_ms:.1f} ms")
    if peak_ram_mb is not None:
        print(f"  - Peak Process RAM Usage       : {peak_ram_mb:.2f} MB")
    print("-" * 70)
    print("Note: 'Total Detected People' is the cumulative sum of detections across")
    print("all images, not the count of unique individuals.")
    print("-" * 70)

    print("Breakdown by Density Category:")
    for cat in CATEGORIES:
        cat_records = [r for r in results_records if r["dataset_category"] == cat]
        cat_success = [r for r in cat_records if r["processing_status"] == "SUCCESS"]
        cat_people = sum(r["detected_person_count"] for r in cat_success)
        cat_avg = (cat_people / len(cat_success)) if cat_success else 0.0
        print(
            f"  - {cat:<15}: {len(cat_records):2d} processed "
            f"({len(cat_success)} success), {cat_people:4d} people counted "
            f"(avg {cat_avg:.1f}/img)"
        )

    print("=" * 70)
    print(f"Annotated images saved to : {output_path}")
    print(f"Results CSV saved to      : {csv_file}")
    print(f"Benchmark JSON saved to   : {benchmark_file}")
    print("=" * 70)


if __name__ == "__main__":
    run_pipeline()
