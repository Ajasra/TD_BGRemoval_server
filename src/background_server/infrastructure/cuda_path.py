"""Prepend NVIDIA CUDA DLL paths to PATH on Windows so onnxruntime-gpu finds nvrtc, cublas, etc.

onnxruntime-gpu and its [cuda,cudnn] extras install nvidia-* packages into site-packages.
Their bin/ (and lib/) dirs are not on the system PATH, so loading e.g. nvrtc64_120_0.dll
during inference can fail. This runs at app startup before any ONNX Runtime use.
"""

import os
import sys


def setup_nvidia_path() -> None:
    """Prepend nvidia package bin/lib dirs from site-packages to PATH (Windows only)."""
    if sys.platform != "win32":
        return
    added: list[str] = []
    for sp in sys.path:
        if not sp or not os.path.isdir(sp):
            continue
        nvidia_dir = os.path.join(sp, "nvidia")
        if not os.path.isdir(nvidia_dir):
            continue
        try:
            for name in os.listdir(nvidia_dir):
                subdir = os.path.join(nvidia_dir, name)
                if not os.path.isdir(subdir):
                    continue
                for sub in ("bin", "lib"):
                    d = os.path.join(subdir, sub)
                    if os.path.isdir(d) and d not in added:
                        added.append(d)
                        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
        except OSError:
            continue
