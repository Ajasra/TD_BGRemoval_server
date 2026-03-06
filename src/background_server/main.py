"""CLI entry: load config, run pipeline."""

import os
import signal
import sys
from pathlib import Path

# Before any ONNX Runtime / CUDA use: add nvidia package bin/lib to PATH on Windows
# so nvrtc64_120_0.dll and other CUDA DLLs are found (see infrastructure/cuda_path.py)
from background_server.infrastructure.cuda_path import setup_nvidia_path

setup_nvidia_path()

from background_server.presentation.cli import parse_args, resolve_config_path
from background_server.application.pipeline import run_pipeline


def _exit_on_sigint(_signum: int, _frame: object) -> None:
    """Force process exit on Ctrl+C so NDI/ONNX threads cannot block shutdown."""
    os._exit(0)


def main() -> None:
    """Entry point for background-server command."""
    signal.signal(signal.SIGINT, _exit_on_sigint)

    args = parse_args()
    config_path = resolve_config_path(args.config)
    if not config_path.is_file():
        print(f"Error: config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)
    run_pipeline(config_path)


if __name__ == "__main__":
    main()
