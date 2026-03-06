"""Abstract frame source interface. Input sources yield frames and metadata."""

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class FrameSource(ABC):
    """Abstract interface for a video frame source (NDI or camera)."""

    @abstractmethod
    def next_frame(self) -> Optional[np.ndarray]:
        """Return the next frame as RGB (H, W, 3) or None if not available."""
        ...

    @property
    @abstractmethod
    def width(self) -> int:
        """Frame width in pixels."""
        ...

    @property
    @abstractmethod
    def height(self) -> int:
        """Frame height in pixels."""
        ...

    @property
    @abstractmethod
    def fps(self) -> float:
        """Frame rate (frames per second)."""
        ...
