"""NDI receiver as frame source. Find source by name, receive frames as RGB."""

import logging
import time
from typing import Optional

import numpy as np

from background_server.infrastructure.input.base import FrameSource

logger = logging.getLogger(__name__)

try:
    import NDIlib as ndi
except ImportError:
    try:
        import ndi  # type: ignore
    except ImportError:
        ndi = None  # type: ignore


def is_ndi_available() -> bool:
    """Return True if ndi-python is installed and usable (NDI SDK required separately)."""
    return ndi is not None


def destroy_ndi() -> None:
    """
    De-initialize the NDI library. Call once at process shutdown after all NDI
    receivers/senders are destroyed so background threads exit and the process can close.
    """
    if ndi is not None:
        try:
            ndi.destroy()
            logger.info("NDI library destroyed")
        except Exception as e:
            logger.warning("NDI destroy: %s", e)


def create_ndi_source(ndi_source_name: str) -> Optional["NDISource"]:
    """
    Find NDI source by name, create receiver, connect. Returns NDISource or None on failure.
    Uses find instance (v2) and longer scan like yolo_server; caller should retry with delay if None.
    """
    if ndi is None:
        logger.error("NDIlib not available; install ndi-python and NDI SDK")
        return None
    if not ndi.initialize():
        logger.error("NDI initialize failed")
        return None

    ndi_find = ndi.find_create_v2()
    if ndi_find is None:
        logger.error("NDI find_create_v2 failed")
        return None

    try:
        sources = []
        last_count = 0
        # Scan up to 10s; stop when source list stable or target found (same as yolo_server)
        for attempt in range(10):
            ndi.find_wait_for_sources(ndi_find, 1000)
            sources = ndi.find_get_current_sources(ndi_find)
            current_count = len(sources) if sources else 0
            if current_count != last_count:
                logger.info("NDI discovery: %d source(s) found", current_count)
                last_count = current_count
            if sources and attempt >= 2:
                target_found = any(
                    ndi_source_name.lower() in (s.ndi_name or "").lower() for s in sources
                )
                if target_found or attempt >= 4:
                    break

        if not sources:
            logger.warning("No NDI sources found after scan")
            return None

        logger.info(
            "NDI sources available: %s",
            [s.ndi_name for s in sources],
        )

        # Match by name: exact -> case-insensitive exact -> partial -> reverse partial (same as yolo_server)
        target = next((s for s in sources if (s.ndi_name or "") == ndi_source_name), None)
        if not target:
            target = next(
                (s for s in sources if (s.ndi_name or "").lower() == ndi_source_name.lower()),
                None,
            )
        if not target:
            target = next(
                (s for s in sources if ndi_source_name.lower() in (s.ndi_name or "").lower()),
                None,
            )
        if not target:
            target = next(
                (s for s in sources if (s.ndi_name or "").lower() in ndi_source_name.lower()),
                None,
            )

        if target is None:
            logger.warning(
                "NDI source %r not found. Available: %s",
                ndi_source_name,
                [s.ndi_name for s in sources],
            )
            return None

        recv_create = ndi.RecvCreateV3()
        recv_create.color_format = ndi.RECV_COLOR_FORMAT_BGRX_BGRA
        recv = ndi.recv_create_v3(recv_create)
        if recv is None:
            logger.error("ndi.recv_create_v3 failed")
            return None
        ndi.recv_connect(recv, target)
        logger.info("NDI connected to: %s", target.ndi_name)
        # Brief pause for connection to stabilize (same as yolo_server)
        time.sleep(1.0)
        # Warmup: wait for first frame so pipeline does not see immediate no-frame (up to ~3s)
        initial_width, initial_height = 1920, 1080
        for _ in range(6):
            frame_type, video_frame, _, _ = ndi.recv_capture_v2(recv, 500)
            if frame_type == ndi.FRAME_TYPE_VIDEO and video_frame is not None:
                initial_width = video_frame.xres
                initial_height = video_frame.yres
                ndi.recv_free_video_v2(recv, video_frame)
                logger.debug("NDI first frame received: %dx%d", initial_width, initial_height)
                break
        return NDISource(recv, target, width=initial_width, height=initial_height)
    except Exception as e:
        logger.warning("NDI source setup failed: %s", e)
        return None
    finally:
        if ndi_find is not None:
            try:
                ndi.find_destroy(ndi_find)
            except Exception:
                pass


class NDISource(FrameSource):
    """NDI receiver as frame source. Frames as RGB (H, W, 3)."""

    def __init__(
        self,
        recv: object,
        source: object,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        self._recv = recv
        self._source = source
        if width is not None and height is not None:
            self._width = width
            self._height = height
            self._size_initialized = True
            logger.info("NDI resolution: %dx%d", self._width, self._height)
        else:
            self._width = 1920
            self._height = 1080
            self._size_initialized = False
        self._fps = 30.0

    def _init_size_from_frame(self, xres: int, yres: int) -> None:
        if not self._size_initialized:
            self._width = xres
            self._height = yres
            self._size_initialized = True
            logger.info("NDI resolution: %dx%d", self._width, self._height)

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
        if ndi is None:
            return None
        try:
            frame_type, video_frame, _, _ = ndi.recv_capture_v2(self._recv, 300)
            if frame_type != ndi.FRAME_TYPE_VIDEO or video_frame is None:
                return None
            self._init_size_from_frame(video_frame.xres, video_frame.yres)
            # data is BGRX/BGRA; copy and convert to RGB
            data = np.copy(video_frame.data)
            ndi.recv_free_video_v2(self._recv, video_frame)
            if data.ndim == 3 and data.shape[2] >= 3:
                rgb = data[:, :, :3][:, :, ::-1].copy()  # BGR to RGB
            else:
                rgb = data[:, :, :3].copy()
            return rgb
        except Exception as e:
            logger.debug("NDI recv_capture failed: %s", e)
            return None

    def close(self) -> None:
        if ndi is not None and self._recv is not None:
            try:
                ndi.recv_destroy(self._recv)
            except Exception:
                pass
            self._recv = None
        logger.debug("NDI receiver closed")
