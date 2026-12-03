"""
optimize.py
-----------
Controlled parameter optimization and benchmarking for crowd counting.
Evaluates confidence thresholds [0.15, 0.25, 0.35] across image sizes [320, 416, 640]
against ground-truth annotations. Uses sequential single-image disk loading so it runs
safely within the 1 GB RAM budget of a Raspberry Pi 3B+.
"""

import argparse
import gc
import sys
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import PersonDetector
from src.evaluator import calculate_mae, calculate_mape
from src.image_processor import load_image
from src.utils import collect_dataset_images, get_peak_memory_mb


# Parameter grid
CONF_THRESHOLDS = [0.15, 0.25, 0.35]
IMAGE_SIZES = [320, 416, 640]


def parse_arguments(argv=None) -> argparse.Namespace:
    """Parse CLI arguments for parameter optimization."""
    parser = argparse.ArgumentParser(
        description="Run controlled parameter optimization experiments (confidence and image size)."
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=str(PROJECT_ROOT / "dataset"),
        help="Path to dataset directory.",
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=str(PROJECT_ROOT / "dataset" / "ground_truth.csv"),
        help="Path to ground truth annotations CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=str(PROJECT_ROOT / "output" / "optimization_results.csv"),
        help="Path where optimization results CSV will be saved.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Pretrained YOLO model or NCNN model folder.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "pytorch", "ncnn"],
        default="auto",
        help="Inference backend ('auto', 'pytorch', 'ncnn').",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device (cpu).",
    )
    return parser.parse_args(argv)


def run_experiments(
    dataset_dir: Path,
    ground_truth_file: Path,
    output_csv_file: Path,
    model_name: str = "yolov8n.pt",
    device: str = "cpu",
    backend: str = "auto",
) -> List[Dict[str, Any]]:
    """
    Run grid-search optimization across confidence thresholds and image resolutions.
    Loads one image at a time from disk to avoid pre-loading the dataset into RAM.

    Args:
        dataset_dir: Path to dataset folder.
        ground_truth_file: Path to ground_truth.csv.
        output_csv_file: Path to save optimization_results.csv.
        model_name: Model name, weights path, or NCNN directory.
        device: Compute device ('cpu').
        backend: Inference backend ('auto', 'pytorch', 'ncnn').

    Returns:
        List of experiment result dictionaries.
    """
    if not ground_truth_file.exists():
        raise FileNotFoundError(f"Ground-truth file not found: {ground_truth_file}")

    # Load ground-truth annotations
    gt_df = pd.read_csv(ground_truth_file)
    gt_lookup = {}
    for _, row in gt_df.iterrows():
        fname = str(row["image_filename"]).strip()
        val = row.get("actual_person_count", None)
        if pd.notna(val) and str(val).strip() != "":
            try:
                gt_lookup[fname] = int(round(float(val)))
            except (ValueError, TypeError):
                pass

    if not gt_lookup:
        raise ValueError("Ground-truth file has no valid 'actual_person_count' annotations.")

    # Collect image file paths only (no pixel buffers cached in RAM)
    image_items = collect_dataset_images(dataset_dir)
    if not image_items:
        raise FileNotFoundError(f"No images found in dataset: {dataset_dir}")

    total_images = len(image_items)
    print(f"Loaded {len(gt_lookup)} ground-truth annotations for {total_images} dataset images.")

    # Initialize model ONCE on CPU
    local_model = PROJECT_ROOT / "models" / model_name
    model_target = str(local_model) if local_model.exists() else model_name
    detector = PersonDetector(
        model_name_or_path=model_target,
        device=device,
        backend=backend,
    )

    # Warm-up inference using only the first readable image, then immediately release it
    for img_path, _ in image_items:
        warmup_img = load_image(img_path)
        if warmup_img is not None:
            print("[Warm-up] Performing initial warm-up inference on CPU...")
            detector.detect(warmup_img, conf_threshold=0.25, imgsz=320)
            del warmup_img
            gc.collect()
            break

    results_table = []
    total_configs = len(CONF_THRESHOLDS) * len(IMAGE_SIZES)
    config_idx = 0

    print("=" * 85)
    print(f"{'Exp':<4} | {'Conf':<6} | {'Size':<6} | {'MAE':<7} | {'MAPE':<8} | {'Latency':<10} | {'Avg Pred':<9} | {'Total Det':<9}")
    print("=" * 85)

    for imgsz in IMAGE_SIZES:
        for conf in CONF_THRESHOLDS:
            config_idx += 1

            preds = []
            acts = []
            inference_times = []
            total_detections_in_exp = 0

            # Sequential single-image loading keeps peak memory low on 1 GB RAM devices
            for img_path, _cat in image_items:
                img_arr = load_image(img_path)
                if img_arr is None:
                    continue

                fname = img_path.name
                try:
                    res = detector.detect(img_arr, conf_threshold=conf, imgsz=imgsz)
                    p_count = res.count
                    inf_time = res.inference_time
                except Exception as e:
                    print(f"  [Warning] Inference failed on {fname} (size={imgsz}, conf={conf}): {e}")
                    del img_arr
                    gc.collect()
                    continue

                del img_arr
                gc.collect()

                total_detections_in_exp += p_count
                inference_times.append(inf_time)

                if fname in gt_lookup:
                    preds.append(p_count)
                    acts.append(gt_lookup[fname])

            mae = calculate_mae(preds, acts)
            mape = calculate_mape(preds, acts)
            avg_pred = float(pd.Series(preds).mean()) if preds else 0.0
            avg_latency_ms = (sum(inference_times) / len(inference_times)) * 1000.0 if inference_times else 0.0

            results_table.append({
                "confidence_threshold": conf,
                "image_size": imgsz,
                "mae": round(mae, 2) if mae is not None else None,
                "mape": round(mape, 2) if mape is not None else None,
                "avg_inference_time_ms": round(avg_latency_ms, 1),
                "avg_predicted_count": round(avg_pred, 2),
                "total_detections": total_detections_in_exp,
            })

            mae_str = f"{mae:<7.2f}" if mae is not None else "N/A    "
            mape_str = f"{mape:<7.2f}%" if mape is not None else "N/A     "
            print(
                f"[{config_idx}/{total_configs}] | {conf:<6.2f} | {imgsz:<6d} | "
                f"{mae_str} | {mape_str} | {avg_latency_ms:<7.1f} ms | "
                f"{avg_pred:<9.2f} | {total_detections_in_exp:<9d}"
            )

    print("=" * 85)

    peak_ram = get_peak_memory_mb()
    if peak_ram is not None:
        print(f"Peak Process RAM Usage: {peak_ram:.2f} MB")

    # Save to output/optimization_results.csv
    output_csv_file.parent.mkdir(parents=True, exist_ok=True)
    df_results = pd.DataFrame(results_table)
    df_results.to_csv(output_csv_file, index=False)
    print(f"\n[Saved] Optimization experiment results saved to: {output_csv_file}\n")

    return results_table


def print_comparison_and_recommendation(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compare optimization results, identify best configurations,
    and discuss trade-offs for Raspberry Pi 3B+ (1 GB RAM, ARM Cortex-A53).
    """
    df = pd.DataFrame(results)

    valid_mae = df.dropna(subset=["mae"])
    valid_mape = df.dropna(subset=["mape"])

    best_mae_row = valid_mae.loc[valid_mae["mae"].idxmin()] if not valid_mae.empty else df.iloc[0]
    best_mape_row = valid_mape.loc[valid_mape["mape"].idxmin()] if not valid_mape.empty else df.iloc[0]
    fastest_row = df.loc[df["avg_inference_time_ms"].idxmin()]

    print("=" * 75)
    print("                 EXPERIMENTAL RESULTS COMPARISON")
    print("=" * 75)
    print("1. Lowest MAE (Best Absolute Accuracy):")
    print(f"   - Configuration : Conf = {best_mae_row['confidence_threshold']}, Image Size = {int(best_mae_row['image_size'])}")
    print(f"   - MAE           : {best_mae_row['mae']:.2f} people (MAPE: {best_mae_row['mape']:.2f}%)")
    print(f"   - Latency       : {best_mae_row['avg_inference_time_ms']:.1f} ms / image")
    print(f"   - Total Count   : {int(best_mae_row['total_detections'])} detections (Avg {best_mae_row['avg_predicted_count']:.2f}/img)")

    print("\n2. Lowest MAPE (Best Percentage Accuracy):")
    print(f"   - Configuration : Conf = {best_mape_row['confidence_threshold']}, Image Size = {int(best_mape_row['image_size'])}")
    print(f"   - MAPE          : {best_mape_row['mape']:.2f}% (MAE: {best_mape_row['mae']:.2f} people)")
    print(f"   - Latency       : {best_mape_row['avg_inference_time_ms']:.1f} ms / image")

    print("\n3. Best Speed (Fastest CPU Inference):")
    print(f"   - Configuration : Conf = {fastest_row['confidence_threshold']}, Image Size = {int(fastest_row['image_size'])}")
    print(f"   - Latency       : {fastest_row['avg_inference_time_ms']:.1f} ms / image")
    print(f"   - MAE           : {fastest_row['mae']:.2f} people (MAPE: {fastest_row['mape']:.2f}%)")

    print("\n" + "-" * 75)
    print("4. RASPBERRY PI 3B+ EDGE TRADE-OFF NOTES (1 GB RAM, ARM Cortex-A53)")
    print("-" * 75)
    print("Default Edge Setting: Image Size = 320, Confidence Threshold = 0.25 (or 0.15 for denser scenes)")
    print("Trade-off Summary:")
    print("  - Image Size 320x320 cuts input pixels and FLOPs by 75% vs 640x640, fitting")
    print("    safely inside 1 GB RAM and reducing Cortex-A53 compute time per image.")
    print("  - Lower resolution trades away small/distant person accuracy (higher MAE).")
    print("  - If higher accuracy is needed and longer wait times are acceptable, pass")
    print("    '--imgsz 416 --conf 0.15' or export to NCNN for ARM NEON acceleration.")
    print("  - Physical Raspberry Pi 3B+ hardware latency must be measured on-device.")
    print("=" * 75)

    return {
        "best_mae": best_mae_row.to_dict(),
        "best_mape": best_mape_row.to_dict(),
        "fastest": fastest_row.to_dict(),
    }


def main(argv=None):
    args = parse_arguments(argv)
    print("=" * 75)
    print("     CROWD ESTIMATION MODEL PARAMETER OPTIMIZATION")
    print("=" * 75)
    print(f"Dataset Folder    : {args.dataset_dir}")
    print(f"Ground Truth File : {args.ground_truth}")
    print(f"Output CSV File   : {args.output_csv}")
    print(f"Backend           : {args.backend}")
    print(f"Confidence Grid   : {CONF_THRESHOLDS}")
    print(f"Image Size Grid   : {IMAGE_SIZES}")
    print("=" * 75)

    results = run_experiments(
        dataset_dir=Path(args.dataset_dir),
        ground_truth_file=Path(args.ground_truth),
        output_csv_file=Path(args.output_csv),
        model_name=args.model,
        device=args.device,
        backend=args.backend,
    )

    print_comparison_and_recommendation(results)


if __name__ == "__main__":
    main()
