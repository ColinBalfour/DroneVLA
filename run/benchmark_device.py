#!/usr/bin/env python3
"""
On-device benchmark: COSMOS Reason 2 + RL head inference.

Loads pre-rendered images from a directory or video file, runs the full
COSMOS embedding → RL policy pipeline, and records per-frame:
  - Inference time  (COSMOS + RL predict combined), ms
  - RAM usage       (system), MB
  - GPU memory      (PyTorch allocated), MB  — unified with RAM on Jetson
  - Board power     (Jetson Orin Nano INA3221 sysfs), W

Saves a three-panel plot and JSON summary to --output_dir.


# Drop page cache / slab cache to defragment physical memory
sudo sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
# Check how much contiguous memory NvMap has available
cat /sys/kernel/debug/nvmap/iovmm/clients 2>/dev/null || true



Usage:
    python run/benchmark_device.py \\
        --images   /path/to/frames/  \\
        --checkpoint /path/to/model.zip \\
        [--output_dir ./benchmark_results] \\
        [--model_id  nvidia/Cosmos-Reason2-2B] \\
        [--algorithm PPO] \\
        [--device    cuda] \\
        [--max_frames 200]
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import cv2
import numpy as np
import psutil
import torch

import matplotlib
matplotlib.use("Agg")  # headless-safe; plt.show() is a no-op but savefig always works
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cosmos_inference import CosmosReason2Inference
import policy_classes  # noqa: F401 — provides the classes the bundled checkpoint pickle references


# ── Jetson Orin Nano power reader ────────────────────────────────────────────

class JetsonPowerReader:
    """Read total board power via jtop (jetson-stats). Returns None on non-Jetson hosts."""

    def __init__(self) -> None:
        self._jtop = None
        self.available: bool = False
        try:
            from jtop import jtop as Jtop
            self._jtop = Jtop()
            self._jtop.start()
            self.available = True
        except Exception as e:
            print(f"[Benchmark] jtop unavailable: {e}")

    def read_watts(self) -> Optional[float]:
        if not self.available or self._jtop is None:
            return None
        try:
            power = self._jtop.power
            # jetson-stats v3+: power['tot']['cur'] is total board power in mW
            return power['tot']['cur'] / 1000.0
        except Exception:
            return None

    def close(self) -> None:
        if self._jtop is not None:
            try:
                self._jtop.close()
            except Exception:
                pass


# ── memory helpers ────────────────────────────────────────────────────────────

def _ram_used_mb() -> float:
    return psutil.virtual_memory().used / (1024 ** 2)


def _gpu_allocated_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 ** 2)
    return 0.0


# ── frame source ──────────────────────────────────────────────────────────────

_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}


def iter_frames(source: str, max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
    """Yield BGR uint8 frames from a video file or image directory (sorted by name)."""
    source = str(source)
    if Path(source).suffix.lower() in _VIDEO_EXTS:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {source}")
        count = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                yield frame
                count += 1
                if max_frames and count >= max_frames:
                    break
        finally:
            cap.release()
    else:
        files = sorted(
            (p for p in Path(source).iterdir() if p.suffix.lower() in _IMAGE_EXTS),
            key=lambda p: p.name,
        )
        if not files:
            raise FileNotFoundError(f"No image files found in: {source}")
        for i, f in enumerate(files):
            frame = cv2.imread(str(f))
            if frame is None:
                print(f"  [warn] skipping unreadable file: {f.name}")
                continue
            yield frame
            if max_frames and (i + 1) >= max_frames:
                break


# ── RL model loader ───────────────────────────────────────────────────────────

def _load_rl_model(checkpoint: str, algorithm: str, device: str):
    """Load an SB3 / sb3-contrib checkpoint via direct PPO/SAC/RPPO.load()."""
    checkpoint = str(checkpoint)
    # lr_schedule cloudpickle deserialization triggers a TorchScript error at
    # load time; provide a dummy to bypass it (never called during inference).
    _inf_objects: Dict[str, Any] = {'lr_schedule': lambda _: 0.0}

    algo = algorithm.upper()
    if algo == "PPO":
        from stable_baselines3 import PPO
        return PPO.load(checkpoint, device=device, custom_objects=_inf_objects)
    elif algo == "SAC":
        from stable_baselines3 import SAC
        return SAC.load(checkpoint, device=device,
                        custom_objects={**_inf_objects, 'buffer_size': 1})
    elif algo == "RPPO":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO.load(checkpoint, device=device, custom_objects=_inf_objects)
    else:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Use PPO, SAC, or RPPO.")


# ── plotting ──────────────────────────────────────────────────────────────────

def _moving_avg(values: list, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (x_indices, smoothed_values) with NaN-aware windowed mean."""
    arr = np.array([v if v is not None else np.nan for v in values], dtype=np.float64)
    out = np.full_like(arr, np.nan)
    for i in range(window - 1, len(arr)):
        win = arr[i - window + 1 : i + 1]
        valid = win[np.isfinite(win)]
        if valid.size:
            out[i] = valid.mean()
    x = np.arange(len(arr))
    return x[window - 1 :], out[window - 1 :]


def _subplot(
    ax: plt.Axes,
    x: list,
    values: list,
    ylabel: str,
    title: str,
    color: str,
    window: int,
    unit: str = "",
) -> None:
    """Render one metric panel: raw scatter + moving-average line + summary title."""
    clean = [v if v is not None else np.nan for v in values]
    arr = np.array(clean, dtype=np.float64)
    finite = arr[np.isfinite(arr)]

    ax.plot(x, arr, alpha=0.3, color=color, linewidth=0.6, label="per frame")
    if len(x) > window:
        ma_x, ma_y = _moving_avg(clean, window)
        ax.plot(ma_x, ma_y, color=color, linewidth=2.0, label=f"moving avg (w={window})")

    if finite.size:
        stats = (
            f"mean={finite.mean():.1f}{unit}  "
            f"p50={np.median(finite):.1f}{unit}  "
            f"p95={np.percentile(finite, 95):.1f}{unit}  "
            f"max={finite.max():.1f}{unit}"
        )
        ax.set_title(f"{title}\n{stats}", fontsize=9)
    else:
        ax.set_title(title, fontsize=9)

    ax.set_xlabel("Frame", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)


def plot_and_save(
    frame_indices: list,
    inference_ms: list,
    ram_mb: list,
    gpu_mb: list,
    power_w: list,
    output_dir: str,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    plot_path = os.path.join(output_dir, f"benchmark_{stamp}.png")

    window = max(5, len(frame_indices) // 20)
    has_gpu = any(g > 0 for g in gpu_mb)
    has_power = any(p is not None for p in power_w)

    fig, axes = plt.subplots(3, 1, figsize=(12, 12), tight_layout=True)
    fig.suptitle(
        f"On-device Inference Benchmark  ({len(frame_indices)} frames)",
        fontsize=12,
        fontweight="bold",
    )

    # ── panel 1: inference time ───────────────────────────────────────────────
    _subplot(
        axes[0], frame_indices, inference_ms,
        ylabel="Time (ms)", title="Inference Time  (COSMOS embed + RL predict)",
        color="#2196F3", window=window, unit=" ms",
    )

    # ── panel 2: memory ───────────────────────────────────────────────────────
    ax2 = axes[1]
    if has_gpu:
        ax2.plot(frame_indices, ram_mb, alpha=0.3, color="#4CAF50", linewidth=0.6, label="RAM per frame")
        ax2.plot(frame_indices, gpu_mb, alpha=0.3, color="#FF9800", linewidth=0.6, label="GPU alloc per frame")
        if len(frame_indices) > window:
            r_x, r_y = _moving_avg(ram_mb, window)
            g_x, g_y = _moving_avg(gpu_mb, window)
            ax2.plot(r_x, r_y, color="#4CAF50", linewidth=2.0, label=f"RAM avg (w={window})")
            ax2.plot(g_x, g_y, color="#FF9800", linewidth=2.0, label=f"GPU avg (w={window})")
        ax2.set_title("Memory Usage  (RAM + GPU allocated — unified on Jetson)", fontsize=9)
        ax2.set_xlabel("Frame", fontsize=8)
        ax2.set_ylabel("Memory (MB)", fontsize=8)
        ax2.tick_params(labelsize=7)
        ax2.legend(fontsize=7)
        ax2.grid(True, alpha=0.25)
    else:
        _subplot(
            axes[1], frame_indices, ram_mb,
            ylabel="Memory (MB)", title="RAM Usage",
            color="#4CAF50", window=window, unit=" MB",
        )

    # ── panel 3: power ────────────────────────────────────────────────────────
    if has_power:
        _subplot(
            axes[2], frame_indices, power_w,
            ylabel="Power (W)", title="Board Power  (VDD_IN via INA3221)",
            color="#F44336", window=window, unit=" W",
        )
    else:
        axes[2].text(
            0.5, 0.5,
            "Power data unavailable\n"
            "(no INA3221 sysfs node found — not a Jetson, or sensor not accessible)",
            ha="center", va="center", transform=axes[2].transAxes,
            fontsize=10, color="gray",
        )
        axes[2].set_title("Board Power", fontsize=9)
        axes[2].set_xlabel("Frame", fontsize=8)
        axes[2].set_ylabel("Power (W)", fontsize=8)

    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return plot_path


# ── summary JSON ──────────────────────────────────────────────────────────────

def _arr_stats(values: list) -> dict:
    arr = np.array([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "median": None, "p95": None, "max": None}
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def save_summary(data: dict, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"benchmark_summary_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return path


# ── main benchmark loop ───────────────────────────────────────────────────────

def run_benchmark(args: argparse.Namespace) -> None:
    # ── COSMOS model ─────────────────────────────────────────────────────────
    print(f"[Benchmark] Loading COSMOS model: {args.model_id}")
    cosmos = CosmosReason2Inference(
        model_id=args.model_id,
        layers_to_keep=[0,1,2,3,4,5,6]
        )

    # ── RL checkpoint ─────────────────────────────────────────────────────────
    print(f"[Benchmark] Loading RL checkpoint: {args.checkpoint}")
    model = _load_rl_model(
        checkpoint=args.checkpoint,
        algorithm=args.algorithm,
        device=args.device,
    )

    # Determine expected observation shape from the loaded model.
    # Training used RendererBuffer which stacks N frames along axis-0:
    #   pool_embeddings=True  → obs_shape = (frame_stack, hidden_dim)
    #   pool_embeddings=False → obs_shape = (frame_stack, seq_len, hidden_dim)
    obs_shape = model.observation_space.shape
    frame_stack_n = obs_shape[0]
    embedding_shape = obs_shape[1:]          # (hidden_dim,) or (seq_len, hidden_dim)
    pool_embeddings = len(embedding_shape) == 1

    print(
        f"[Benchmark] obs_shape={obs_shape}  "
        f"frame_stack={frame_stack_n}  "
        f"embedding={embedding_shape}  "
        f"pool={pool_embeddings}"
    )

    # Pre-fill frame buffer with zeros (mirrors RendererBuffer padding on reset)
    zero_emb = np.zeros(embedding_shape, dtype=np.float32)
    frame_buffer: collections.deque = collections.deque(
        [zero_emb.copy() for _ in range(frame_stack_n)],
        maxlen=frame_stack_n,
    )

    # ── power sensor ─────────────────────────────────────────────────────────
    if args.full_benchmark:
        power_reader = JetsonPowerReader()
        if power_reader.available:
            print("[Benchmark] jtop power sensor connected.")
        else:
            print("[Benchmark] jtop unavailable — power column will be empty.")

    # ── storage ───────────────────────────────────────────────────────────────
    frame_indices: list = []
    inference_ms: list = []
    ram_mb: list = []
    gpu_mb: list = []
    power_w: list = []

    print(f"[Benchmark] Starting inference loop (max_frames={args.max_frames or 'all'}) ...")
    print(f"{'Frame':>6}  {'Time (ms)':>10}  {'RAM (MB)':>10}  {'GPU (MB)':>10}  {'Power (W)':>10}")
    print("-" * 58)

    for frame_idx, bgr_frame in enumerate(iter_frames(args.images, args.max_frames)):
        t_start = time.perf_counter()

        # COSMOS embedding — same logic as BlenderCOSMOS._embed()
        with torch.no_grad():
            raw_emb = cosmos.get_final_fused_embeddings(bgr_frame, args.prompt)
            # raw_emb: (1, seq_len, hidden_dim) tensor
            if pool_embeddings:
                embedding = raw_emb[0].mean(dim=0).cpu().float().numpy()  # (hidden_dim,)
            else:
                embedding = raw_emb[0].cpu().float().numpy()              # (seq_len, hidden_dim)

        # Frame stack
        frame_buffer.append(embedding)
        stacked_obs = np.stack(list(frame_buffer), axis=0)  # (frame_stack, *embedding_shape)

        # RL predict (action discarded — we only care about timing)
        model.predict(stacked_obs, deterministic=True)

        t_end = time.perf_counter()

        elapsed_ms = (t_end - t_start) * 1000.0

        frame_indices.append(frame_idx)
        inference_ms.append(elapsed_ms)

        if args.full_benchmark:
            r = _ram_used_mb()
            g = _gpu_allocated_mb()
            p = power_reader.read_watts()
            ram_mb.append(r)
            gpu_mb.append(g)
            power_w.append(p)
            if frame_idx % 10 == 0:
                p_str = f"{p:9.2f}" if p is not None else "       N/A"
                print(f"{frame_idx:>6}  {elapsed_ms:>10.1f}  {r:>10.0f}  {g:>10.0f}  {p_str}")

    if args.full_benchmark:
        power_reader.close()

    n = len(frame_indices)
    if n == 0:
        print("[Benchmark] No frames processed — check --images path.")
        return

    # ── summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 58)
    print("  BENCHMARK SUMMARY")
    print("=" * 58)
    t_arr = np.array(inference_ms)

    print(f"  Frames processed  : {n}")
    print(f"  Inference time    : mean={t_arr.mean():.1f}ms  "
          f"p50={np.median(t_arr):.1f}ms  "
          f"p95={np.percentile(t_arr, 95):.1f}ms  "
          f"max={t_arr.max():.1f}ms")

    if args.full_benchmark:
        r_arr = np.array(ram_mb)
        g_arr = np.array(gpu_mb)
        pw = [p for p in power_w if p is not None]
        print(f"  RAM usage         : mean={r_arr.mean():.0f}MB  max={r_arr.max():.0f}MB")
        if g_arr.max() > 0:
            print(f"  GPU allocated     : mean={g_arr.mean():.0f}MB  max={g_arr.max():.0f}MB")
        if pw:
            pw_arr = np.array(pw)
            print(f"  Board power       : mean={pw_arr.mean():.2f}W  max={pw_arr.max():.2f}W")
        else:
            print("  Board power       : N/A (no INA3221 sensor)")
        print("=" * 58)

        # summary = {
        #     "frames": n,
        #     "inference_time_ms": _arr_stats(inference_ms),
        #     "ram_mb": _arr_stats(ram_mb),
        #     "gpu_allocated_mb": _arr_stats(gpu_mb),
        #     "power_w": _arr_stats(power_w),
        #     "model_id": args.model_id,
        #     "checkpoint": str(args.checkpoint),
        #     "device": args.device,
        # }

        # ── plots ─────────────────────────────────────────────────────────────
        # plot_path = plot_and_save(
        #     frame_indices=frame_indices,
        #     inference_ms=inference_ms,
        #     ram_mb=ram_mb,
        #     gpu_mb=gpu_mb,
        #     power_w=power_w,
        #     output_dir=args.output_dir,
        # )
        # summary_path = save_summary(summary, args.output_dir)

        # print(f"\n  Plot saved    → {plot_path}")
        # print(f"  Summary saved → {summary_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark COSMOS Reason 2 + RL agent on device (Jetson Orin Nano).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--images", required=True,
        help="Video file (.mp4/.avi/…) or directory of pre-rendered images.",
    )
    parser.add_argument(
        "--checkpoint", required=True,
        help="SB3 model checkpoint (.zip).",
    )
    parser.add_argument(
        "--output_dir", default="benchmark_results",
        help="Directory for plots and JSON summary.",
    )
    parser.add_argument(
        "--model_id", default="nvidia/Cosmos-Reason2-2B",
        help="HuggingFace model ID for CosmosReason2Inference.",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "You are a drone navigating a 3D indoor environment. Describe the obstacles, open space, and navigability of the scene ahead."
        ),
        help="Text prompt for COSMOS embeddings (must match training).",
    )
    parser.add_argument(
        "--algorithm", default="PPO",
        help="RL algorithm (PPO / SAC / RPPO).",
    )
    parser.add_argument(
        "--device", default="cuda",
        help="PyTorch device: cuda or cpu.",
    )
    parser.add_argument(
        "--max_frames", type=int, default=None,
        help="Maximum number of frames to process (omit to process all).",
    )
    parser.add_argument(
        "--full_benchmark", action="store_true",
        help="Enable full resource tracking (RAM, GPU, power) and save plots/JSON. Disabled by default to reduce memory usage on Jetson.",
    )

    args = parser.parse_args()
    args.layers_to_keep = list(range(7))
    run_benchmark(args)


if __name__ == "__main__":
    main()
