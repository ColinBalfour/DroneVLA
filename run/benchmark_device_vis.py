#!/usr/bin/env python3
"""
benchmark_device_vis.py — benchmark_device.py + ZeroMQ streaming for remote visualization.

Runs identical COSMOS + RL inference on the Jetson, but publishes per-frame results
(filename, action, timing stats) over ZMQ PUSH so benchmark_viewer.py on a remote
machine can render live annotated video without any display memory on the Jetson.

No image data is transmitted — the viewer loads images from a local mirror directory
using the filename from the stream. Install: pip install pyzmq

Jetson usage:
    python run/benchmark_device_vis.py \
        --images /path/to/frames/ \
        --checkpoint /path/to/model.zip \
        --model_id embedl/Cosmos-Reason2-2B-W4A16-Edge2 \
        [--stream_port 5555]

Viewer machine (images must be a local mirror of --images):
    python run/benchmark_viewer.py --images /local/mirror/frames/ --host <jetson-ip>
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
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import psutil
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cosmos_inference import CosmosReason2Inference
import policy_classes  # noqa: F401 — provides the classes the bundled checkpoint pickle references


# ── Jetson power reader ───────────────────────────────────────────────────────

class JetsonPowerReader:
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
            return self._jtop.power['tot']['cur'] / 1000.0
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


# ── frame source (yields name + frame) ───────────────────────────────────────

_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}


def iter_frames_named(
    source: str, max_frames: Optional[int] = None
) -> Iterator[Tuple[str, np.ndarray]]:
    """Yield (name, BGR-frame) pairs. name is a bare filename (image dirs) or
    virtual 'frame_NNNNNN.jpg' (video) for the viewer to look up locally."""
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
                yield f"frame_{count:06d}.jpg", frame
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
            yield f.name, frame
            if max_frames and (i + 1) >= max_frames:
                break


def _count_frames(source: str, max_frames: Optional[int]) -> int:
    source_p = Path(source)
    if source_p.is_dir():
        n = len([p for p in source_p.iterdir() if p.suffix.lower() in _IMAGE_EXTS])
    else:
        n = -1  # unknown for video
    return min(n, max_frames) if (max_frames and n > 0) else n


# ── RL model loader ───────────────────────────────────────────────────────────

def _load_rl_model(checkpoint: str, algorithm: str, device: str):
    checkpoint = str(checkpoint)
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
        raise ValueError(f"Unknown algorithm '{algorithm}'.")


# ── ZMQ publisher ─────────────────────────────────────────────────────────────

def _make_zmq_socket(port: int):
    """Create a PUSH socket bound to *:port. Returns (ctx, socket) or (None, None)."""
    try:
        import zmq
        ctx = zmq.Context()
        sock = ctx.socket(zmq.PUSH)
        sock.setsockopt(zmq.SNDHWM, 3)   # drop old frames rather than queuing
        sock.setsockopt(zmq.LINGER, 0)    # don't hang on close
        sock.bind(f"tcp://*:{port}")
        print(f"[Benchmark] ZMQ PUSH bound on tcp://*:{port}")
        print(f"[Benchmark] Start viewer: python run/benchmark_viewer.py --host <this-ip> --port {port}")
        return ctx, sock
    except Exception as e:
        print(f"[Benchmark] ZMQ unavailable ({e}) — streaming disabled.")
        return None, None


def _zmq_send(sock, msg: dict) -> None:
    if sock is None:
        return
    try:
        import zmq
        sock.send_string(json.dumps(msg), zmq.DONTWAIT)
    except Exception:
        pass  # viewer not connected or queue full — silently drop


# ── main benchmark loop ───────────────────────────────────────────────────────

def run_benchmark(args: argparse.Namespace) -> None:
    print(f"[Benchmark] Loading COSMOS model: {args.model_id}")
    cosmos = CosmosReason2Inference(
        model_id=args.model_id,
        layers_to_keep=[0, 1, 2, 3, 4, 5, 6],
    )

    print(f"[Benchmark] Loading RL checkpoint: {args.checkpoint}")
    model = _load_rl_model(
        checkpoint=args.checkpoint,
        algorithm=args.algorithm,
        device=args.device,
    )

    obs_shape = model.observation_space.shape
    frame_stack_n = obs_shape[0]
    embedding_shape = obs_shape[1:]
    pool_embeddings = len(embedding_shape) == 1

    print(
        f"[Benchmark] obs_shape={obs_shape}  frame_stack={frame_stack_n}  "
        f"embedding={embedding_shape}  pool={pool_embeddings}"
    )

    zero_emb = np.zeros(embedding_shape, dtype=np.float32)
    frame_buffer: collections.deque = collections.deque(
        [zero_emb.copy() for _ in range(frame_stack_n)],
        maxlen=frame_stack_n,
    )

    if args.full_benchmark:
        power_reader = JetsonPowerReader()
        if power_reader.available:
            print("[Benchmark] jtop power sensor connected.")

    total_frames = _count_frames(args.images, args.max_frames)
    zmq_ctx, zmq_sock = _make_zmq_socket(args.stream_port)

    frame_indices: list = []
    inference_ms: list = []
    ram_mb: list = []
    gpu_mb: list = []
    power_w: list = []

    print(f"[Benchmark] Starting inference loop (max_frames={args.max_frames or 'all'}) ...")
    print(f"{'Frame':>6}  {'Time (ms)':>10}  {'RAM (MB)':>10}  {'GPU (MB)':>10}  {'Power (W)':>10}")
    print("-" * 58)

    for frame_idx, (filename, bgr_frame) in enumerate(
        iter_frames_named(args.images, args.max_frames)
    ):
        t_start = time.perf_counter()

        with torch.no_grad():
            raw_emb = cosmos.get_final_fused_embeddings(bgr_frame, args.prompt)
            if pool_embeddings:
                embedding = raw_emb[0].mean(dim=0).cpu().float().numpy()
            else:
                embedding = raw_emb[0].cpu().float().numpy()

        frame_buffer.append(embedding)
        stacked_obs = np.stack(list(frame_buffer), axis=0)

        action, _states = model.predict(stacked_obs, deterministic=args.deterministic)

        t_end = time.perf_counter()
        elapsed_ms = (t_end - t_start) * 1000.0

        r = g = None
        p = None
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
        else:
            if frame_idx % 10 == 0:
                print(f"{frame_idx:>6}  {elapsed_ms:>10.1f}")

        frame_indices.append(frame_idx)
        inference_ms.append(elapsed_ms)

        _zmq_send(zmq_sock, {
            "frame_idx": frame_idx,
            "total_frames": total_frames,
            "filename": filename,
            "action": action.tolist(),
            "inference_ms": elapsed_ms,
            "ram_mb": r,
            "gpu_mb": g,
            "power_w": p,
        })

    if args.full_benchmark:
        power_reader.close()

    _zmq_send(zmq_sock, {"status": "done", "total_frames": len(frame_indices)})

    if zmq_ctx is not None:
        time.sleep(0.5)  # let the done message flush
        zmq_ctx.destroy()

    n = len(frame_indices)
    if n == 0:
        print("[Benchmark] No frames processed.")
        return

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
            print("  Board power       : N/A")
    print("=" * 58)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark COSMOS + RL on Jetson with ZMQ visualization stream.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--images", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", default="benchmark_results")
    parser.add_argument("--model_id", default="nvidia/Cosmos-Reason2-2B")
    parser.add_argument(
        "--prompt",
        default=(
            "You are a drone navigating a 3D indoor environment. "
            "Describe the obstacles, open space, and navigability of the scene ahead."
        ),
    )
    parser.add_argument("--algorithm", default="PPO")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--full_benchmark", action="store_true",
                        help="Track RAM/GPU/power (adds overhead).")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                        help="Use deterministic action selection in policy.predict (default: True). "
                             "Use --no-deterministic to sample stochastically.")
    parser.add_argument("--stream_port", type=int, default=5555,
                        help="ZMQ PUSH port the viewer connects to.")
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
