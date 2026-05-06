# ECE 556 Final Project — VLA for Aerial Robot Navigation

**By Colin Balfour and Hudson Kortus**

## Goal

Control a drone using image and text input.

## Architecture

![Architecture Diagram](Picture1.png)

## Hardware Notes (Jetson Orin Nano)

Running this on a Jetson Orin Nano presents a few challenges. Its shared
memory between the GPU and CPU means that the OS and other applications
running on the Jetson (even just a VS Code SSH instance) can cause problems.
This is because the Transformers library requires contiguous memory during
VLM weight decompression, and even small amounts of memory in its way will
cause it to fail.

Because of this, the provided inference code is extremely lightweight. We
also recommend the following:

- Run the Jetson in **headless mode** with the desktop environment disabled.
- Start from a **fresh reboot** before running inference.
- Use a **simple terminal** instead of a fully featured IDE like VS Code to
  further reduce memory usage and ensure a smooth run.

## Training Environment

This model was trained with a proprietary simulator environment called
**VizFlyt2**, which will be released in the near future. For now, we have
provided files with pre-rendered images and checkpoints for you to play
around with.

---

## Repo layout

```
ece556_code/
├── cosmos_inference.py                       # CosmosReason2Inference VLM wrapper
├── policy_classes.py                         # SB3 policy + feature extractor for the bundled checkpoint
├── run/
│   ├── benchmark_device.py                   # local Jetson benchmark, no streaming
│   ├── benchmark_device_vis.py               # Jetson benchmark + ZMQ stream for remote viewer
│   └── benchmark_viewer.py                   # remote viewer: pulls ZMQ stream, renders, records mp4
└── data/4.5_layers0,1,2,3,4,5,6_pooled/      # bundled demo run (~584 MB)
    ├── checkpoint.zip                        # PPO checkpoint (cleaned of original repo refs)
    ├── run_config.json                       # informational only — not consumed by the scripts
    ├── RGB/                                  # pre-rendered demo frames
    └── RGB1/                                 # alt frame set
```

The bundled checkpoint was re-saved so its pickle refers to
`policy_classes.{EmbeddingTransformerPPOPolicy,TransformerExtractor}` instead
of the original `sim.rl.*` paths. The benchmark scripts `import
policy_classes` before `PPO.load(...)` so unpickling resolves cleanly.

The benchmark scripts add `..` to `sys.path` so `cosmos_inference` and
`policy_classes` resolve when run from anywhere; just invoke from inside
`ece556_code/`.

## Repository Setup

This repo uses **Git LFS** for large files (checkpoints and image data), so make sure it’s installed before cloning:

```bash
git clone [https://github.com/ColinBalfour/DroneVLA](https://github.com/ColinBalfour/DroneVLA)
cd DroneVLA
git lfs install
git lfs pull
```

## Quickstart: live remote visualization

### 1. On the Jetson

Using the bundled demo data:

```bash
cd ece556_code
python run/benchmark_device_vis.py \
    --images   "data/4.5_layers0,1,2,3,4,5,6_pooled/RGB" \
    --checkpoint "data/4.5_layers0,1,2,3,4,5,6_pooled/checkpoint.zip" \
    --model_id embedl/Cosmos-Reason2-2B-W4A16-Edge2 \
    --no-deterministic
```

All flags:

```bash
python run/benchmark_device_vis.py \
    --images /path/to/frames/ \
    --checkpoint /path/to/model.zip \
    --model_id embedl/Cosmos-Reason2-2B-W4A16-Edge2 \
    [--algorithm PPO] \
    [--stream_port 5555] \
    [--no-deterministic]      # sample stochastically instead of deterministic predict
    [--full_benchmark]        # also track RAM/GPU/power (jtop)
    [--max_frames N]
```

Defaults to `deterministic=True` for `model.predict`. Pass `--no-deterministic`
to sample.

### 2. Mirror the image directory locally

The viewer doesn't receive image bytes — it loads them from disk by filename.
Keep a local copy in sync:

```bash
rsync -av jetson:/path/to/frames/ ./local_frames/
```

### 3. On the viewer machine

```bash
python run/benchmark_viewer.py \
    --images ./local_frames/ \
    --host <jetson-ip> \
    [--port 5555] \
    [--display_w 960] \
    [--video_out inference.mp4]              # optional: record annotated mp4
    [--save_dir ./vis_frames --auto_save]    # optional: dump per-frame jpgs
```

Controls inside the viewer window:

- `q` / `ESC` — quit
- `space` — pause / resume
- `s` — save current annotated frame (requires `--save_dir`)

### Video output notes

`--video_out` (no value) defaults to `inference.mp4`. Frames are buffered in
RAM until the stream ends, then written at the *exact* mean inference fps
reported by the Jetson (skipping the first 5 frames as warmup). RAM cost is
~3 MB per frame at 960×1068; long runs may want `--auto_save` instead.

## Dependencies

Jetson side: `torch`, `transformers`, `opencv-python`, `numpy`, `psutil`,
`pyzmq`, `stable-baselines3` (and `sb3-contrib` for `RecurrentPPO`),
optionally `jtop` for power telemetry.

Viewer side: `pyzmq`, `opencv-python`, `numpy`. (No `torch` / `sim/`
imports — `benchmark_viewer.py` is fully standalone.)
