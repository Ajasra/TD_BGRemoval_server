"""
Download SAM 2.1 Hiera checkpoints into models/ directory.
Run from project root: uv run python scripts/download_sam2_ckpts.py
"""

import urllib.request
from pathlib import Path

# Official SAM 2.1 release (09/2024)
BASE = "https://dl.fbaipublicfiles.com/segment_anything_2/092824"
MODELS = [
    ("sam2.1_hiera_tiny.pt", "Fastest; lower quality"),
    ("sam2.1_hiera_small.pt", "Small"),
    ("sam2.1_hiera_base_plus.pt", "Base+"),
    ("sam2.1_hiera_large.pt", "Best quality; slowest"),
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
