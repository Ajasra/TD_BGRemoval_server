"""List available OpenCV cameras with index, name, resolution and framerate.

Usage (from project root):

    uv run python scripts/list_cameras.py
    # or limit the range of indices to probe (default: 0-10)
    uv run python scripts/list_cameras.py --max-index 5

On most systems, camera devices are exposed as integer indices starting at 0.
This script opens each index in the given range, asks for a target resolution
and FPS, then prints what OpenCV actually negotiated with the driver.
On Windows, device names are read via PnP (Get-PnpDevice -Class Camera); order may not match
OpenCV indices on all systems—use names to identify devices, then try indices to find the right one.
"""

import argparse
import logging
import sys

import cv2


logger = logging.getLogger(__name__)


def _get_windows_camera_names() -> list[str]:
    """Return list of video capture device friendly names on Windows.
    Uses PnP (PowerShell) for reliability; order may not match OpenCV indices on all systems.
    Returns [] on non-Windows or on failure.
    """
    if sys.platform != "win32":
        return []
    return _get_windows_camera_names_pnp()


def _get_windows_camera_names_pnp() -> list[str]:
    """Get camera names via PowerShell Get-PnpDevice (PnP class Camera).
    Order may not match OpenCV indices; names are assigned to index 0,1,2,... by list order.
    """
    import subprocess

    try:
        result = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-PnpDevice -Class Camera -ErrorAction SilentlyContinue | ForEach-Object { $_.FriendlyName }",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0 or not result.stdout:
            return []
        names = [s.strip() for s in result.stdout.strip().splitlines() if s.strip()]
        return names
    except Exception:  # noqa: BLE001
        return []


def probe_camera(
    index: int,
    width: int,
    height: int,
    fps: float,
    device_name: str | None = None,
) -> bool:
    """Try to open a camera index and print its properties. Returns True if opened."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return False

    # Request resolution / FPS similar to the main pipeline defaults.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    backend_name = ""
    try:
        backend_name = cap.getBackendName()
    except Exception:
        backend_name = ""

    cap.release()

    # Basic sanity check: if width/height are zero, treat as not usable.
    if actual_width <= 0 or actual_height <= 0:
        return False

    name_str = f' "{device_name}"' if device_name else ""
    backend_str = f" (backend: {backend_name})" if backend_name else ""
    print(
        f"Camera index {index}:{name_str} "
        f"{actual_width}x{actual_height} @ {actual_fps:.1f} fps{backend_str}"
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="List available OpenCV camera devices and their properties."
    )
    parser.add_argument(
        "--max-index",
        type=int,
        default=10,
        help="Highest camera index to probe (inclusive). Default: 10.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1920,
        help="Requested capture width when probing. Default: 1920.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1080,
        help="Requested capture height when probing. Default: 1080.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Requested capture framerate when probing. Default: 30.0.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # On Windows, get device names (PnP list; order may not match OpenCV indices).
    device_names: list[str] = []
    try:
        device_names = _get_windows_camera_names()
    except Exception:  # noqa: BLE001
        pass
    if device_names:
        print("(Names from Windows PnP; order may not match index.)")
        print()

    any_found = False
    for index in range(0, max(0, args.max_index) + 1):
        name = device_names[index] if index < len(device_names) else None
        if probe_camera(index, args.width, args.height, args.fps, device_name=name):
            any_found = True

    if not any_found:
        logger.info(
            "No cameras detected in indices 0-%d. "
            "Try increasing --max-index or checking OS camera permissions.",
            args.max_index,
        )


if __name__ == "__main__":
    main()

