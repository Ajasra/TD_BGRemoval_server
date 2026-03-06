# Project context

## Purpose

Background matting server for live video: input from NDI or camera, background removal via RobustVideoMatting (RVM), output as NDI stream (person only, no background).

## Stack

- **Python 3.10**, **UV** for package management
- **ONNX Runtime GPU** by default (`onnxruntime-gpu[cuda,cudnn]`) – CUDA/cuDNN from pip in venv, no system CUDA install
- **NDI**: ndi-python (requires NDI SDK installed on host)
- **Camera**: OpenCV

## Conventions

- No emoji in code or comments
- Use UV for tests: `uv run pytest [filename]`
- Config: TOML file + env overrides; Pydantic for validation
- Input/output: retry with delay if NDI/camera not found; do not crash
- See `docs/architecture.md` for data flow and module roles
