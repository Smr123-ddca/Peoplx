"""
gui.py
------
Lightweight Tkinter desktop GUI for the Peoplx Crowd Estimation project.
Designed for Raspberry Pi 3B+ (1 GB RAM, Raspberry Pi OS 64-bit Desktop) and PCs.
Uses built-in Tkinter + Pillow (no heavy web servers or Qt/Electron overhead)
and executes inference in an isolated subprocess so memory is released cleanly.
"""

import os
import platform
import subprocess
import sys
import threading
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import CATEGORIES, SUPPORTED_EXTENSIONS, collect_dataset_images, ensure_directories

try:
    import tkinter as tk
    from tkinter import messagebox, scrolledtext, ttk
except ImportError as exc:
    print(
        "[GUI Error] Tkinter is not installed in this Python environment.\n"
        "On Raspberry Pi OS / Debian, install it with:\n"
        "  sudo apt update && sudo apt install -y python3-tk python3-pil.imagetk\n"
        f"Details: {exc}"
    )
    sys.exit(1)

try:
    from PIL import Image, ImageTk
    HAS_PIL_TK = True
except ImportError:
    HAS_PIL_TK = False


def open_folder_in_file_manager(folder: Path) -> None:
    """Open a directory cleanly using the OS file manager."""
    folder.mkdir(parents=True, exist_ok=True)
    system_name = platform.system()
    try:
        if system_name == "Windows":
            os.startfile(str(folder))  # type: ignore[attr-defined]
        elif system_name == "Darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])
    except Exception as e:
        messagebox.showerror("Open Folder Failed", f"Could not open {folder}:\n{e}")


class CrowdEstimationApp:
    """Beginner-friendly lightweight desktop GUI wrapper around main.py and evaluate.py."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Peoplx — Crowd Estimation (Raspberry Pi 3B+ Ready)")
        self.root.geometry("820x620")
        self.root.minsize(720, 520)

        self.dataset_dir = PROJECT_ROOT / "dataset"
        self.output_dir = PROJECT_ROOT / "output"
        ensure_directories(PROJECT_ROOT, dataset_dir=self.dataset_dir, output_dir=self.output_dir)

        self.active_process: Optional[subprocess.Popen] = None
        self.output_images: List[Path] = []
        self.preview_index = 0
        self._photo_ref = None

        self._build_ui()
        self.refresh_dataset_summary()
        self.refresh_preview_list()

    def _build_ui(self) -> None:
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Header
        header = ttk.Label(
            main_frame,
            text="Peoplx Crowd Estimation (YOLO + OpenCV | CPU Low-RAM Mode)",
            font=("TkDefaultFont", 13, "bold"),
        )
        header.pack(anchor=tk.W, pady=(0, 6))

        # Dataset Status Frame
        ds_frame = ttk.LabelFrame(main_frame, text="1. Dataset Status", padding=8)
        ds_frame.pack(fill=tk.X, pady=(0, 8))

        self.dataset_label = ttk.Label(ds_frame, text="Scanning dataset...")
        self.dataset_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(
            ds_frame, text="Refresh", command=self.refresh_dataset_summary
        ).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(
            ds_frame, text="Open Dataset Folder",
            command=lambda: open_folder_in_file_manager(self.dataset_dir),
        ).pack(side=tk.RIGHT, padx=(4, 0))

        # Configuration Frame
        cfg_frame = ttk.LabelFrame(main_frame, text="2. Detection Settings (Pi 3B+ Defaults)", padding=8)
        cfg_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(cfg_frame, text="Image Size:").grid(row=0, column=0, sticky=tk.W, padx=(0, 4))
        self.imgsz_var = tk.StringVar(value="320")
        ttk.Combobox(
            cfg_frame, textvariable=self.imgsz_var, values=["320", "416", "640"], width=8, state="readonly"
        ).grid(row=0, column=1, padx=(0, 14))

        ttk.Label(cfg_frame, text="Confidence:").grid(row=0, column=2, sticky=tk.W, padx=(0, 4))
        self.conf_var = tk.StringVar(value="0.25")
        ttk.Combobox(
            cfg_frame, textvariable=self.conf_var, values=["0.15", "0.25", "0.35"], width=8, state="readonly"
        ).grid(row=0, column=3, padx=(0, 14))

        ttk.Label(cfg_frame, text="Backend:").grid(row=0, column=4, sticky=tk.W, padx=(0, 4))
        self.backend_var = tk.StringVar(value="auto")
        ttk.Combobox(
            cfg_frame, textvariable=self.backend_var, values=["auto", "pytorch", "ncnn"], width=10, state="readonly"
        ).grid(row=0, column=5, padx=(0, 14))

        ttk.Label(cfg_frame, text="Model:").grid(row=0, column=6, sticky=tk.W, padx=(0, 4))
        self.model_var = tk.StringVar(value="yolov8n.pt")
        ttk.Entry(cfg_frame, textvariable=self.model_var, width=18).grid(row=0, column=7)

        # Action Buttons Frame
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X, pady=(0, 8))

        self.run_btn = ttk.Button(btn_frame, text="Run Crowd Estimation", command=self.start_pipeline)
        self.run_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.eval_btn = ttk.Button(btn_frame, text="Run Accuracy Evaluation", command=self.start_evaluation)
        self.eval_btn.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            btn_frame, text="Open Output Folder",
            command=lambda: open_folder_in_file_manager(self.output_dir),
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(btn_frame, text="View CSV Results", command=self.view_csv_results).pack(side=tk.LEFT)

        # Progress bar
        self.progress = ttk.Progressbar(main_frame, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(0, 8))

        # Split Notebook for Live Log & Annotated Preview
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Progress Log
        log_tab = ttk.Frame(notebook, padding=4)
        notebook.add(log_tab, text="Progress & Logs")
        self.log_box = scrolledtext.ScrolledText(log_tab, wrap=tk.WORD, height=16)
        self.log_box.pack(fill=tk.BOTH, expand=True)

        # Tab 2: Lightweight Annotated Image Previewer
        preview_tab = ttk.Frame(notebook, padding=6)
        notebook.add(preview_tab, text="Annotated Image Preview")

        nav_bar = ttk.Frame(preview_tab)
        nav_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(nav_bar, text="< Previous", command=self.prev_preview).pack(side=tk.LEFT)
        ttk.Button(nav_bar, text="Next >", command=self.next_preview).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Button(nav_bar, text="Reload Output List", command=self.refresh_preview_list).pack(side=tk.LEFT)
        self.preview_info = ttk.Label(nav_bar, text="No annotated images loaded.")
        self.preview_info.pack(side=tk.RIGHT)

        self.preview_label = ttk.Label(preview_tab, text="Run estimation to view annotated images here.", anchor=tk.CENTER)
        self.preview_label.pack(fill=tk.BOTH, expand=True)

    def append_log(self, text: str) -> None:
        self.log_box.insert(tk.END, text)
        self.log_box.see(tk.END)

    def refresh_dataset_summary(self) -> None:
        counts = {}
        total = 0
        for cat in CATEGORIES:
            cat_dir = self.dataset_dir / cat
            n = 0
            if cat_dir.is_dir():
                n = sum(
                    1
                    for p in cat_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                )
            counts[cat] = n
            total += n
        self.dataset_label.config(
            text=(
                f"Total: {total} images  |  "
                f"Low: {counts['low_density']}  |  "
                f"Medium: {counts['medium_density']}  |  "
                f"High: {counts['high_density']}"
            )
        )

    def _set_running(self, running: bool) -> None:
        state = tk.DISABLED if running else tk.NORMAL
        self.run_btn.config(state=state)
        self.eval_btn.config(state=state)
        if running:
            self.progress.start(12)
        else:
            self.progress.stop()

    def _run_subprocess(self, cmd: List[str], label: str) -> None:
        if self.active_process is not None and self.active_process.poll() is None:
            messagebox.showinfo("Task Running", "Please wait for the current task to finish.")
            return

        self._set_running(True)
        self.log_box.delete("1.0", tk.END)
        self.append_log(f"--- Starting {label} ---\nCommand: {' '.join(cmd)}\n\n")

        def worker():
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                self.active_process = proc
                if proc.stdout is not None:
                    for line in proc.stdout:
                        self.root.after(0, self.append_log, line)
                code = proc.wait()
                self.root.after(0, self.append_log, f"\n--- Finished (exit code {code}) ---\n")
            except Exception as err:
                self.root.after(0, self.append_log, f"\n[Error] {err}\n")
            finally:
                self.active_process = None
                self.root.after(0, self._set_running, False)
                self.root.after(0, self.refresh_dataset_summary)
                self.root.after(0, self.refresh_preview_list)

        threading.Thread(target=worker, daemon=True).start()

    def start_pipeline(self) -> None:
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "src" / "main.py"),
            "--imgsz", self.imgsz_var.get(),
            "--conf", self.conf_var.get(),
            "--backend", self.backend_var.get(),
            "--model", self.model_var.get().strip() or "yolov8n.pt",
        ]
        self._run_subprocess(cmd, "Crowd Estimation Pipeline")

    def start_evaluation(self) -> None:
        cmd = [sys.executable, str(PROJECT_ROOT / "src" / "evaluate.py")]
        self._run_subprocess(cmd, "Accuracy Evaluation")

    def view_csv_results(self) -> None:
        csv_path = self.output_dir / "crowd_estimation_results.csv"
        if not csv_path.is_file():
            messagebox.showinfo("No CSV Yet", "No results CSV found yet. Run Crowd Estimation first.")
            return

        win = tk.Toplevel(self.root)
        win.title("Results CSV — crowd_estimation_results.csv")
        win.geometry("760x420")
        txt = scrolledtext.ScrolledText(win, wrap=tk.NONE)
        txt.pack(fill=tk.BOTH, expand=True)
        txt.insert("1.0", csv_path.read_text(encoding="utf-8", errors="replace"))
        txt.config(state=tk.DISABLED)

    def refresh_preview_list(self) -> None:
        self.output_images = [p for p, _ in collect_dataset_images(self.output_dir)]
        self.preview_index = 0
        self._render_preview()

    def prev_preview(self) -> None:
        if not self.output_images:
            return
        self.preview_index = (self.preview_index - 1) % len(self.output_images)
        self._render_preview()

    def next_preview(self) -> None:
        if not self.output_images:
            return
        self.preview_index = (self.preview_index + 1) % len(self.output_images)
        self._render_preview()

    def _render_preview(self) -> None:
        if not self.output_images:
            self.preview_info.config(text="No annotated images found in output/.")
            self.preview_label.config(image="", text="No annotated images found yet.")
            return

        if not HAS_PIL_TK:
            self.preview_info.config(text=f"{len(self.output_images)} output images available.")
            self.preview_label.config(
                text="Install Pillow ImageTk (sudo apt install python3-pil.imagetk) to preview images inside GUI,\n"
                "or click 'Open Output Folder' to view them directly."
            )
            return

        img_path = self.output_images[self.preview_index]
        self.preview_info.config(
            text=f"[{self.preview_index + 1}/{len(self.output_images)}] {img_path.parent.name}/{img_path.name}"
        )
        try:
            with Image.open(img_path) as pil_img:
                pil_img.thumbnail((680, 380))
                self._photo_ref = ImageTk.PhotoImage(pil_img)
                self.preview_label.config(image=self._photo_ref, text="")
        except Exception as e:
            self.preview_label.config(image="", text=f"Could not render preview: {e}")


def main() -> None:
    root = tk.Tk()
    CrowdEstimationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
