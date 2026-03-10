# Background Matting NDI Server

Video background removal server: capture from **NDI**, **camera**, or **file** (watch folder), run [RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting) (RVM) or [SAM 2](https://github.com/facebookresearch/sam2) (Segment Anything Model 2), then stream via **NDI** or save combined images to disk. Choose the matting backend in config: **RVM** (default) or **SAM 2** (single-person via center-point or center-box prompt; mask selection configurable). Output can be a **composited image** (person on green or custom background) or an **alpha mask only** (black-and-white with gradients) for matting on the receiver side.

**Input modes:**

| Mode   | Config preset      | Description |
|--------|--------------------|-------------|
| **NDI**   | `--config ndi`     | Receive from NDI source, send result via NDI. |
| **Camera**| `--config cam`     | Capture from OpenCV camera, send result via NDI. |
| **File**  | `--config file`    | Watch a folder for images; run matting and save combined (original \| mask) to an output folder. No NDI. |

Default config is `config.toml`; presets use `config.ndi.toml`, `config.cam.toml`, `config.file.toml`.

## Requirements

- **Python 3.10** (ndi-python compatibility when using NDI)
- **NVIDIA GPU** and up-to-date **driver** (for GPU inference)
- **NDI SDK** (for NDI and camera modes only): [NDI SDK Download](https://ndi.video/for-developers/ndi-sdk/download/). Not required for **file** mode (no NDI used).  
  Note: `ndi-python` is pinned to 5.1.1.1 for Windows + Python 3.10 wheel compatibility.

CUDA and cuDNN are **not** installed separately: they are provided by pip packages in the project venv (`onnxruntime-gpu[cuda,cudnn]`).

## Setup

1. Install [UV](https://docs.astral.sh/uv/).
2. Clone the repo and sync dependencies.

   **File-only (no NDI)** – for folder watch and image/video processing only:

   ```powershell
   cd background_server
   uv sync
   ```

   **Full (with NDI)** – for NDI/camera input and output:

   ```powershell
   cd background_server
   uv sync --extra ndi
   ```

3. For NDI/camera modes: install the **NDI SDK** from the link above (Windows x64).
4. Download RVM models (once). Recommended: MobileNetV3 (speed/quality balance). For best quality use ResNet50.

   ```powershell
   uv run python scripts/download_models.py
   ```

   Or manually download from [RVM releases](https://github.com/PeterL1n/RobustVideoMatting/releases) (e.g. `rvm_mobilenetv3_fp16.onnx`) and set `model_path` in config.

5. Configure: use **config.toml** (default) or a preset: **config.ndi.toml**, **config.cam.toml**, **config.file.toml**. Copy from `config.example.toml` if needed. Set `matting_architecture` (rvm or sam2), and for your mode: NDI source name (ndi), camera index (cam; see [Camera mode](#camera-mode-input_type--camera) and `scripts/list_cameras.py`), or file input/output folders (file). **Note:** NDI and camera presets require `uv sync --extra ndi`; file preset works with the default install.

**Optional – SAM 2 backend:** To use `matting_architecture = "sam2"`, install the SAM 2 extra (PyTorch with CUDA is pulled from the PyTorch index on Windows/Linux) and optionally download checkpoints:

   ```powershell
   uv sync --extra sam2
   # For NDI/camera + SAM 2: uv sync --extra ndi --extra sam2
   uv run python scripts/download_sam2_ckpts.py
   ```

   Or leave `sam2_checkpoint` empty in config to load from HuggingFace (e.g. `facebook/sam2-hiera-large`).

## Run

```powershell
uv run background-server
# or
uv run python -m background_server
```

Use `--config` to choose a config file or preset (default: `config.toml`):

```powershell
uv run background-server                     # config.toml
uv run background-server --config ndi        # config.ndi.toml
uv run background-server --config cam         # config.cam.toml
uv run background-server --config file        # config.file.toml
uv run background-server --config path/to/custom.toml
```

Presets **ndi**, **cam**, and **file** resolve to `config.<preset>.toml` in the current directory. Any other value is treated as a path to a TOML file.

## Camera mode (`input_type = "camera"`)

Set `camera_index` in `config.cam.toml` (e.g. `0` for the first device). To see which index corresponds to which camera (and its resolution/framerate), run:

```powershell
uv run python scripts/list_cameras.py
```

Optionally limit the range of indices to probe (default 0–10):

```powershell
uv run python scripts/list_cameras.py --max-index 5
```

On Windows, the script also prints each device’s **name** (from PnP); the order of names may not always match OpenCV indices—use the printed names to identify the device, then set that index in config.

## Model choice

**RVM** (matting_architecture = "rvm"):

| Model        | File                      | Use case                          |
|-------------|---------------------------|-----------------------------------|
| MobileNetV3 | rvm_mobilenetv3_fp16.onnx | Default: best speed/quality balance |
| ResNet50    | rvm_resnet50_fp16.onnx    | Best quality; higher GPU use      |

**SAM 2** (matting_architecture = "sam2"): segments a single person. Set `sam2_variant` to tiny, small, base_plus, or large. Use `scripts/download_sam2_ckpts.py` or HuggingFace.

| Config option | Default | Description |
|---------------|---------|-------------|
| `sam2_prompt` | `center_point` | `center_point` = single point at image center; `center_box` = box around center (often includes full person). |
| `sam2_mask_selection` | `largest_area` | When multiple masks are returned: `first` = use first; `largest_area` = use mask with largest area (recommended to avoid face-only cut). |
| `sam2_box_ratio` | `0.7` | When `sam2_prompt = "center_box"`: box size as fraction of image (0.2–1.0). Try 0.6–0.8 if the person is cut off. |

## Output options

| Config option | Default | Description |
|---------------|---------|-------------|
| `output_mode` | `composite` | `composite` = person on background (e.g. green screen); `mask` = black-and-white alpha mask with gradients only (for doing matting on the NDI receiver). |
| `background` | `"green"` | When `output_mode = "composite"`: `"green"` or RGB list `[r, g, b]` in 0–1. |

When `output_mode = "mask"`, the NDI stream is a grayscale image (R=G=B=alpha): black = transparent, white = opaque. Use any channel as alpha on the receiver.

## File mode (`input_type = "file"`)

In file mode the server does **not** use NDI. It watches an input folder (e.g. `input/`) at a configurable interval and, when it finds:

- an **image** (`.png`, `.jpg`, `.jpeg`): runs matting and saves a **combined image** to the output folder: **left half** = original image, **right half** depends on `output_mode`:
  - `output_mode = "mask"`: alpha mask (grayscale)
  - `output_mode = "composite"`: composited image (person on background)
- a **video** (`.mp4`, `.avi`): runs matting on every frame and saves two **H.264 MP4** videos to the output folder:
  - `<name>.orig.mp4` – processed original frames
  - `<name>.mask.mp4` – second stream; contents depend on `output_mode`:
    - `output_mode = "mask"`: grayscale alpha mask frames
    - `output_mode = "composite"`: composited frames (person on background)

Useful for batch testing or pipelines that don't need live NDI.

| Config option | Default | Description |
|---------------|---------|-------------|
| `file_input_folder` | `"input"` | Folder to watch for images/videos (relative to config file or absolute). |
| `file_output_folder` | `"output"` | Folder where combined images and videos are saved. |
| `file_check_interval_sec` | `5.0` | Seconds between folder checks. |
| `file_remove_after_process` | `true` | Remove the input file after successful processing to avoid reprocessing. |

**Resolution:** Controlled by `resolution_mode`:

- `resolution_mode = "fit"` (default): when `input_width` and `input_height` are set, each frame is **fitted** (no stretch): **larger** images/frames are **center-cropped** to that size; **smaller** ones are **padded with black** to that size.
- `resolution_mode = "original"`: keep the original file resolution and aspect ratio; `input_width` / `input_height` are ignored and no scaling is applied before matting.

Output image file name: `<original_stem>_combined.png`; output video file names: `<name>.orig.mp4` and `<name>.mask.mp4`.

Run with: `uv run background-server --config file` (uses `config.file.toml`).

## Debug

Set `debug = true` in config to draw the current **framerate** (e.g. `29.3 fps`) at the top-left corner of the output. Useful for tuning resolution and model choice.

## Optional: CPU-only

On machines without GPU, install the CPU extra and set `device: cpu` in config:

```powershell
uv sync --extra cpu
```

## Tests

```powershell
uv run pytest
```

## Project layout

- `src/background_server/` – main package (config, main, pipeline)
- `src/background_server/infrastructure/` – input (NDI, camera; file mode in pipeline), output (NDI), matting (RVM ONNX, SAM 2)
- `config.toml` – default config; `config.ndi.toml`, `config.cam.toml`, `config.file.toml` – presets for each input mode
- `scripts/` – utilities: `download_models.py`, `download_sam2_ckpts.py`, `list_cameras.py` (list cameras with index, name, resolution, framerate)
- `docs/` – architecture and design
# TD_BGRemoval_server
