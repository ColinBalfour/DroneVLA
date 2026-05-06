#!/usr/bin/env python3
"""
benchmark_viewer.py — live visualization client for benchmark_device_vis.py.

Connects to the Jetson ZMQ stream, loads images from a local mirror directory,
and renders an annotated OpenCV window showing the frame, velocity action, and
inference statistics.

Requirements: pip install pyzmq opencv-python numpy

Usage:
    python run/benchmark_viewer.py \
        --images /local/mirror/of/jetson/frames/ \
        --host 192.168.1.x \
        [--port 5555] \
        [--display_w 960] \
        [--save_dir ./vis_frames]

Controls:
    q / ESC  — quit
    space    — pause/resume
    s        — save current frame to --save_dir

The --images directory must contain the same filenames as the Jetson's --images
directory (an rsync mirror works well: rsync -av jetson:/path/frames/ ./frames/).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional, List, Tuple

import cv2
import numpy as np


# ── display constants ─────────────────────────────────────────────────────────

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_BAR_H = 28          # pixels per action bar row
_BAR_PAD = 6         # vertical padding between bars
_LABEL_W = 50        # pixels reserved for action label on left
_VALUE_W = 70        # pixels reserved for value text on right
_STATS_LINE_H = 22   # pixels per stats text line
_ALPHA = 0.55        # overlay transparency


# ── drawing helpers ───────────────────────────────────────────────────────────

def _overlay_rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                  color=(20, 20, 20), alpha: float = _ALPHA) -> None:
    """Draw a semi-transparent filled rectangle."""
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return
    bg = np.full_like(roi, color)
    img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1 - alpha, bg, alpha, 0)


def _text(img: np.ndarray, txt: str, x: int, y: int, scale: float = 0.5,
          color=(220, 220, 220), thickness: int = 1) -> None:
    cv2.putText(img, txt, (x, y), _FONT, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(img, txt, (x, y), _FONT, scale, color, thickness, cv2.LINE_AA)


def draw_stats_overlay(img: np.ndarray, frame_idx: int, total_frames: int,
                        inference_ms: Optional[float], ram_mb: Optional[float],
                        gpu_mb: Optional[float], power_w: Optional[float]) -> None:
    """Render stats box in top-left corner."""
    lines = []
    if total_frames > 0:
        lines.append(f"Frame  {frame_idx + 1} / {total_frames}")
    else:
        lines.append(f"Frame  {frame_idx + 1}")
    if inference_ms is not None:
        lines.append(f"Infer  {inference_ms:.0f} ms  ({1000/inference_ms:.1f} fps)")
    if ram_mb is not None:
        lines.append(f"RAM    {ram_mb/1024:.2f} GB")
    if gpu_mb is not None and gpu_mb > 0:
        lines.append(f"GPU    {gpu_mb/1024:.2f} GB")
    if power_w is not None:
        lines.append(f"Power  {power_w:.1f} W")

    pad = 6
    box_w = 200
    box_h = pad * 2 + len(lines) * _STATS_LINE_H
    _overlay_rect(img, pad, pad, pad + box_w, pad + box_h)
    for i, line in enumerate(lines):
        _text(img, line, pad * 2, pad + (i + 1) * _STATS_LINE_H - 4)


def draw_velocity_arrow(img: np.ndarray, action: List[float]) -> None:
    """Draw a 2D compass arrow on the image showing forward/lateral intent.

    action[0] → forward/back (maps to up/down on screen)
    action[1] → left/right   (maps to left/right on screen)
    """
    if len(action) < 1:
        return

    h, w = img.shape[:2]
    cx = w // 2
    cy = int(h * 0.78)
    radius = min(w, h) // 8
    scale = radius * 0.9

    # compass circle
    cv2.circle(img, (cx, cy), radius + 2, (0, 0, 0), 2)
    cv2.circle(img, (cx, cy), radius + 2, (60, 60, 60), 1)

    fwd = float(action[0]) if len(action) >= 1 else 0.0
    lat = float(action[1]) if len(action) >= 2 else 0.0

    dx = int(lat * scale)
    dy = -int(fwd * scale)  # screen Y is flipped vs world forward

    end_x = cx + dx
    end_y = cy + dy

    magnitude = (dx ** 2 + dy ** 2) ** 0.5
    if magnitude < 3:
        # stationary dot
        cv2.circle(img, (cx, cy), 5, (100, 255, 100), -1)
        return

    g = int(min(255, 80 + 175 * magnitude / scale))
    arrow_color = (0, g, 30)
    cv2.arrowedLine(img, (cx, cy), (end_x, end_y), (0, 0, 0), 5, tipLength=0.35)
    cv2.arrowedLine(img, (cx, cy), (end_x, end_y), arrow_color, 3, tipLength=0.35)
    cv2.circle(img, (cx, cy), 5, (255, 255, 255), -1)

    # cardinal tick marks (0=Forward=up, 90=Right, 180=Back, 270=Left)
    for angle_deg in [0, 90, 180, 270]:
        rad = angle_deg * np.pi / 180
        tx = int(np.sin(rad) * radius)
        ty = -int(np.cos(rad) * radius)
        ti = int(np.sin(rad) * (radius - 7))
        tiy = -int(np.cos(rad) * (radius - 7))
        cv2.line(img, (cx + ti, cy + tiy), (cx + tx, cy + ty), (150, 150, 150), 1)


def draw_action_bars(canvas: np.ndarray, action: List[float],
                     y_start: int, area_h: int, area_w: int) -> None:
    """Draw horizontal bars for each action dimension below the image."""
    n = len(action)
    if n == 0:
        return

    slot_h = area_h // n
    bar_h = min(_BAR_H, slot_h - _BAR_PAD)
    bar_x0 = _LABEL_W
    bar_x1 = area_w - _VALUE_W
    bar_w = bar_x1 - bar_x0
    cx = bar_x0 + bar_w // 2  # zero line

    # subtle grid line at zero
    cv2.line(canvas, (cx, y_start), (cx, y_start + area_h), (70, 70, 70), 1)

    for i, val in enumerate(action):
        slot_y = y_start + i * slot_h
        bar_y = slot_y + (slot_h - bar_h) // 2

        # bar background
        cv2.rectangle(canvas, (bar_x0, bar_y), (bar_x1, bar_y + bar_h), (35, 35, 35), -1)
        cv2.rectangle(canvas, (bar_x0, bar_y), (bar_x1, bar_y + bar_h), (70, 70, 70), 1)

        # filled portion
        clamped = max(-1.0, min(1.0, float(val)))
        fill_len = int(abs(clamped) * bar_w // 2)
        if fill_len > 0:
            if clamped >= 0:
                x1, x2 = cx, cx + fill_len
                color = (30, 200, 60)
            else:
                x1, x2 = cx - fill_len, cx
                color = (60, 60, 220)
            cv2.rectangle(canvas, (x1, bar_y + 2), (x2, bar_y + bar_h - 2), color, -1)

        # center marker
        cv2.line(canvas, (cx, bar_y + 2), (cx, bar_y + bar_h - 2), (150, 150, 150), 1)

        # label (a0, a1, …)
        label = f"a{i}"
        _text(canvas, label, 4, bar_y + bar_h // 2 + 5, scale=0.45, color=(180, 180, 180))

        # value text
        _text(canvas, f"{val:+.3f}", bar_x1 + 4, bar_y + bar_h // 2 + 5,
              scale=0.45, color=(180, 180, 180))


def build_frame(bgr: np.ndarray, msg: dict, display_w: int) -> np.ndarray:
    """Compose the full display frame: image + arrow + stats + action bars."""
    action: List[float] = msg.get("action", [])
    n_actions = len(action)

    # resize image to display width
    h, w = bgr.shape[:2]
    display_h = int(h * display_w / w)
    img = cv2.resize(bgr, (display_w, display_h), interpolation=cv2.INTER_LINEAR)

    # overlays on the image
    draw_stats_overlay(
        img,
        frame_idx=msg.get("frame_idx", 0),
        total_frames=msg.get("total_frames", -1),
        inference_ms=msg.get("inference_ms"),
        ram_mb=msg.get("ram_mb"),
        gpu_mb=msg.get("gpu_mb"),
        power_w=msg.get("power_w"),
    )
    if n_actions >= 1:
        draw_velocity_arrow(img, action)

    if n_actions == 0:
        return img

    # action bars strip below the image
    bar_area_h = max(40, n_actions * (_BAR_H + _BAR_PAD) + _BAR_PAD)
    canvas = np.zeros((display_h + bar_area_h, display_w, 3), dtype=np.uint8)
    canvas[:display_h] = img
    # thin separator
    cv2.line(canvas, (0, display_h), (display_w, display_h), (80, 80, 80), 1)
    draw_action_bars(canvas, action, display_h, bar_area_h, display_w)

    return canvas


# ── main viewer loop ──────────────────────────────────────────────────────────

def run_viewer(args: argparse.Namespace) -> None:
    try:
        import zmq
    except ImportError:
        sys.exit("pyzmq not installed. Run: pip install pyzmq")

    images_dir = Path(args.images) if args.images else None
    if images_dir and not images_dir.is_dir():
        sys.exit(f"--images directory not found: {images_dir}")

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    ctx = zmq.Context()
    sock = ctx.socket(zmq.PULL)
    sock.setsockopt(zmq.RCVHWM, 5)
    sock.connect(f"tcp://{args.host}:{args.port}")
    sock.setsockopt(zmq.RCVTIMEO, 8000)  # ms — show timeout message after 8s

    print(f"[Viewer] Connected to tcp://{args.host}:{args.port}")
    print(f"[Viewer] Images dir: {images_dir}")
    print(f"[Viewer] Controls: q/ESC=quit  space=pause  s=save frame")

    cv2.namedWindow("benchmark_vis", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("benchmark_vis", args.display_w, args.display_w * 9 // 16 + 100)

    paused = False
    last_canvas: Optional[np.ndarray] = None
    save_counter = 0

    # We defer VideoWriter creation until the stream ends so we can compute the
    # exact mean fps from the Jetson's reported inference times. Frames are
    # buffered in RAM in the meantime. Skip an initial warmup window when
    # averaging — first frames include model load/warmup spikes.
    video_path: Optional[Path] = Path(args.video_out) if args.video_out else None
    if video_path:
        video_path.parent.mkdir(parents=True, exist_ok=True)
    VIDEO_FPS_WARMUP_SKIP = 5
    video_buffer: list = []  # list[(canvas, inference_ms)]

    def _waiting_screen(msg: str) -> np.ndarray:
        s = np.zeros((200, args.display_w, 3), dtype=np.uint8)
        _text(s, msg, 20, 110, scale=0.6, color=(180, 180, 180))
        return s

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):  # q or ESC
            break
        if key == ord(' '):
            paused = not paused
            print("[Viewer] Paused." if paused else "[Viewer] Resumed.")
        if key == ord('s') and last_canvas is not None and save_dir:
            p = save_dir / f"frame_{save_counter:05d}.jpg"
            cv2.imwrite(str(p), last_canvas)
            print(f"[Viewer] Saved: {p}")
            save_counter += 1

        if paused:
            if last_canvas is not None:
                cv2.imshow("benchmark_vis", last_canvas)
            continue

        # receive message
        try:
            raw = sock.recv_string()
        except Exception:
            # timeout — show waiting message, keep looping
            cv2.imshow("benchmark_vis", _waiting_screen("Waiting for Jetson stream..."))
            continue

        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue

        if msg.get("status") == "done":
            print(f"[Viewer] Stream finished ({msg.get('total_frames', '?')} frames).")
            if last_canvas is not None:
                _text(last_canvas, "DONE", args.display_w // 2 - 40, 50,
                      scale=1.2, color=(0, 255, 100), thickness=2)
                cv2.imshow("benchmark_vis", last_canvas)
                cv2.waitKey(0)
            break

        filename: str = msg.get("filename", "")
        bgr: Optional[np.ndarray] = None

        if images_dir and filename:
            img_path = images_dir / filename
            if img_path.exists():
                bgr = cv2.imread(str(img_path))

        if bgr is None:
            # no local image — show a placeholder with stats/bars only
            ph_h = int(args.display_w * 9 / 16)
            bgr = np.zeros((ph_h, args.display_w, 3), dtype=np.uint8)
            _text(bgr, f"[no image: {filename}]", 10, ph_h // 2,
                  scale=0.6, color=(100, 100, 100))

        canvas = build_frame(bgr, msg, args.display_w)
        last_canvas = canvas
        cv2.imshow("benchmark_vis", canvas)

        if save_dir and args.auto_save:
            p = save_dir / f"frame_{msg.get('frame_idx', save_counter):05d}.jpg"
            cv2.imwrite(str(p), canvas)

        if video_path:
            video_buffer.append((canvas.copy(), msg.get("inference_ms")))

    cv2.destroyAllWindows()
    sock.close()
    ctx.destroy()

    if video_path and video_buffer:
        # Compute exact fps from steady-state inference timings (skip warmup).
        sample = [t for _, t in video_buffer[VIDEO_FPS_WARMUP_SKIP:] if t and t > 0]
        if not sample:
            sample = [t for _, t in video_buffer if t and t > 0]
        if sample:
            mean_ms = sum(sample) / len(sample)
            fps = 1000.0 / mean_ms
            print(f"[Viewer] Mean inference time: {mean_ms:.1f} ms  →  {fps:.2f} fps")
        else:
            fps = args.video_fps
            print(f"[Viewer] No timings in stream; using --video_fps={fps}")

        h0, w0 = video_buffer[0][0].shape[:2]
        w0, h0 = w0 & ~1, h0 & ~1  # mp4v needs even dims
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw_writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w0, h0))
        if not vw_writer.isOpened():
            print(f"[Viewer] Failed to open VideoWriter for {video_path}")
        else:
            print(f"[Viewer] Writing {len(video_buffer)} frames to {video_path} "
                  f"@ {fps:.2f} fps  ({w0}x{h0}) ...")
            for buf_canvas, _ in video_buffer:
                cv = buf_canvas if buf_canvas.shape[:2] == (h0, w0) \
                    else cv2.resize(buf_canvas, (w0, h0))
                vw_writer.write(cv)
            vw_writer.release()
            print(f"[Viewer] Wrote video: {video_path}")

    print("[Viewer] Closed.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remote visualization viewer for benchmark_device_vis.py.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", required=True,
                        help="IP address of the Jetson running benchmark_device_vis.py.")
    parser.add_argument("--port", type=int, default=5555,
                        help="ZMQ port (must match --stream_port on Jetson).")
    parser.add_argument("--images", default=None,
                        help="Local mirror of the Jetson --images directory.")
    parser.add_argument("--display_w", type=int, default=960,
                        help="Width of the display window in pixels.")
    parser.add_argument("--save_dir", default=None,
                        help="Directory to save annotated frames (optional).")
    parser.add_argument("--auto_save", action="store_true",
                        help="Automatically save every received frame to --save_dir.")
    parser.add_argument("--video_out", nargs="?", const="inference.mp4", default=None,
                        help="Path to write annotated frames as an mp4 video. "
                             "Pass --video_out with no value to use 'inference.mp4'. "
                             "Recorded incrementally; finalized when stream ends or viewer quits.")
    parser.add_argument("--video_fps", type=float, default=30.0,
                        help="Playback FPS for --video_out.")
    args = parser.parse_args()
    run_viewer(args)


if __name__ == "__main__":
    main()
