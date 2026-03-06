# Architecture: Background Matting NDI Server

## Overview

The server captures video from **NDI**, **camera**, or **file** (watch folder), runs a selectable matting backend (RVM or SAM 2) for background removal, then either streams the result via **NDI** (ndi/camera modes) or saves combined images to disk (file mode). All in one process; no system CUDA install (CUDA/cuDNN from pip in venv).

## Data flow

**NDI / Camera:**

```
[NDI receiver or Camera] -> frames -> [Pipeline] -> RVM or SAM 2 -> (composite or mask) -> [NDI sender]
```

**File:**

```
[Watch folder] -> load image -> fit resolution (crop/pad) -> [Pipeline] -> RVM or SAM 2 -> (original | mask) -> save to output folder
```

- **Input**: One of: NDI source, camera, or file folder. For NDI/camera: if source not found, retry with delay; do not exit. For file: poll folder at configurable interval; process first image found, then optionally remove it.
- **Matting**: **RVM** (recurrent, frame-by-frame) or **SAM 2** (single-person; prompt: center-point or center-box; mask selection: first or largest_area). In file mode, input is fitted to config resolution: center-crop if larger, black padding if smaller (no stretch).
- **Output**: **NDI modes**: configurable via `output_mode` — **composite** (person on background) or **mask** (alpha only, B&W). Optional **debug**: draw framerate at top-left. **File mode**: combined image (original | mask) saved as PNG; no NDI.

## Components

- **presentation/cli.py**: CLI (`--config` path or preset: ndi, cam, file); `resolve_config_path()`; calls main.
- **application/pipeline.py**: Orchestrates input -> matting -> output. For ndi/camera: frame source -> matting -> NDI send; retry and error handling. For file: polling loop -> load image -> fit resolution -> matting -> save combined image; no NDI.
- **infrastructure/input/**: NDI receiver and OpenCV camera (shared "frame source" interface). File input is handled in pipeline (no separate source class).
- **infrastructure/output/**: NDI sender (not used in file mode).
- **infrastructure/matting/**: RVM ONNX (default), SAM 2 image predictor (optional), and optional PyTorch wrapper.

## Config

TOML file + env; validated with Pydantic. Config can be selected by path or **preset**: `--config ndi` → `config.ndi.toml`, `--config cam` → `config.cam.toml`, `--config file` → `config.file.toml`; default (no `--config`) → `config.toml`.

Key fields: **matting_architecture** (rvm | sam2), **input_type** (ndi | camera | file), ndi_source_name (ndi), camera_index (camera), **file_input_folder** / **file_output_folder** / **file_check_interval_sec** / **file_remove_after_process** (file), model_path (RVM), sam2_* (SAM 2), output_ndi_name, **output_mode** (composite | mask), output_width / output_height, input_width / input_height (and in file mode: fit by crop/pad), background, **debug**, device, input_retry_delay_sec, input_retry_log_interval, input_no_frame_reconnect_after.

## Robustness

- Input not found: retry loop with configurable delay; log at WARNING.
- Source lost mid-stream: catch, release, re-enter retry loop.
- Matting/NDI errors: log, skip frame or reset state; do not crash.
- Process exits only on explicit shutdown (e.g. SIGINT).
