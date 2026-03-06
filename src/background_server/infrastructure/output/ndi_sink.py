"""NDI sender for composited frames (person on background)."""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import NDIlib as ndi
except ImportError:
    try:
        import ndi  # type: ignore
    except ImportError:
        ndi = None  # type: ignore


class NDISink:
    """Send video frames as NDI. Expects RGB (H, W, 3) 0-255 or 0-1; normalizes to BGRX for NDI."""

    def __init__(self, name: str, width: int, height: int, fps: float = 30.0) -> None:
        self._name = name
        self._width = width
        self._height = height
        self._fps = fps
        self._send: Optional[object] = None
        self._video_frame: Optional[object] = None
        self._initialized = False

    def start(self) -> bool:
        """Ensure NDI sender is created and ready. Returns True if ready to send."""
        return self._ensure_initialized()

    def _ensure_initialized(self) -> bool:
        if ndi is None:
            logger.error("NDIlib not available")
            return False
        if self._initialized and self._send is not None:
            return True
        if not ndi.initialize():
            logger.error("NDI initialize failed")
            return False
        self._send = ndi.send_create()
        if self._send is None:
            logger.error("ndi.send_create failed")
            return False
        # Preallocate BGRX frame for NDI
        self._video_frame = ndi.VideoFrameV2()
        self._video_frame.xres = self._width
        self._video_frame.yres = self._height
        self._video_frame.FourCC = ndi.FOURCC_VIDEO_TYPE_BGRX
        self._video_frame.data = np.zeros((self._height, self._width, 4), dtype=np.uint8)
        self._initialized = True
        logger.info("NDI sender created: %s %dx%d", self._name, self._width, self._height)
        return True

    def send(self, frame: np.ndarray) -> bool:
        """
        Send one frame. frame: RGB (H, W, 3), uint8 0-255 or float 0-1.
        Frame is always resized to (self._width, self._height) so output resolution is exact.
        Returns True on success.
        """
        if not self._ensure_initialized() or self._video_frame is None:
            return False
        try:
            if frame.dtype == np.float32 or frame.dtype == np.float64:
                frame = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
            # Always resize to exact output dimensions (avoids wrong resolution from NDI)
            if frame.shape[0] != self._height or frame.shape[1] != self._width:
                frame = self._resize(frame)
            # RGB to BGRX
            bgr = frame[:, :, ::-1].copy() if frame.shape[2] >= 3 else frame
            bgrx = np.zeros((self._height, self._width, 4), dtype=np.uint8)
            bgrx[:, :, :3] = bgr
            bgrx[:, :, 3] = 255
            self._video_frame.data = bgrx
            # Force NDI frame dimensions so receivers always see correct resolution
            self._video_frame.xres = self._width
            self._video_frame.yres = self._height
            ndi.send_send_video_v2(self._send, self._video_frame)
            return True
        except Exception as e:
            logger.debug("NDI send failed: %s", e)
            return False

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        import cv2
        return cv2.resize(frame, (self._width, self._height), interpolation=cv2.INTER_LINEAR)

    def close(self) -> None:
        if ndi is not None and self._send is not None:
            try:
                ndi.send_destroy(self._send)
            except Exception:
                pass
            self._send = None
        self._initialized = False
        logger.debug("NDI sender closed")
