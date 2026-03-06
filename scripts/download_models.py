"""
Download RVM ONNX models into models/ directory.
Run from project root: uv run python scripts/download_models.py
"""

import urllib.request
from pathlib import Path

# Official RVM release URLs (v1.0.0)
BASE = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0"
MODELS = [
    ("rvm_mobilenetv3_fp16.onnx", "Recommended: speed/quality balance"),
    ("rvm_resnet50_fp16.onnx", "Best quality, higher GPU use"),
]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True)

    for filename, desc in MODELS:
        path = models_dir / filename
        if path.exists():
            print(f"Already exists: {path}")
            continue
        url = f"{BASE}/{filename}"
        print(f"Downloading {filename} ({desc})...")
        try:
            urllib.request.urlretrieve(url, path)
            print(f"Saved: {path}")
        except Exception as e:
            print(f"Failed to download {filename}: {e}")


if __name__ == "__main__":
    main()
