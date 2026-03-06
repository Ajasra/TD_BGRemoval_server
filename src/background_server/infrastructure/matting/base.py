"""Abstract matting interface: frame + state -> fgr, pha, new state."""

from abc import ABC, abstractmethod
from typing import Any, List, Tuple

import numpy as np


class MattingModel(ABC):
    """Abstract interface for a matting model (e.g. RVM)."""

    @abstractmethod
    def process(
        self, frame: np.ndarray, recurrent_state: List[Any]
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        """
        Process one frame. Returns (foreground, alpha, new_recurrent_state).
        frame: RGB (H, W, 3) normalized 0-1 or (1, 3, H, W).
        """
        ...
