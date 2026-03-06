"""OpenCV camera as frame source. BGR to RGB; returns None on read failure."""

import logging
from typing import Optional

import cv2
import numpy as np

from background_server.infrastructure.input.base import FrameSource

logger = logging.getLogger(__name__)


class CameraSource(FrameSource):
    """OpenCV VideoCapture as frame source. Frames as RGB (H, W, 3) 0-255; normalize in pipeline."""

    def __init__(self, camera_index: int = 0, width: int = 1920, height: int = 1080, fps: float = 30.0) -> None:
        self._camera_index = camera_index
        self._requested_width = width
        self._requested_height = height
        self._requested_fps = fps
        self._cap: Optional[cv2.VideoCapture] = None
        self._width = width
        self._height = height
        self._fps = fps
        self._open()

    def _open(self) -> bool:
        """Open or reopen camera. Returns True if successful."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cap = cv2.VideoCapture(self._camera_index)
        if not self._cap.isOpened():
            logger.warning("Camera %s failed to open", self._camera_index)
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._requested_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._requested_height)
        self._cap.set(cv2.CAP_PROP_FPS, self._requested_fps)
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self._requested_width)
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self._requested_height)
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS) or self._requested_fps)
        logger.info("Camera opened: %dx%d @ %.1f fps", self._width, self._height, self._fps)
        return True

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps

    def next_frame(self) -> Optional[np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            return None
        ret, bgr = self._cap.read()
        if not ret or bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        logger.debug("Camera closed")

    def reopen(self) -> bool:
        """Try to reopen camera (e.g. after disconnect). Returns True if successful."""
        return self._open()
