"""SAM 2 image predictor as MattingModel: single-person mask via center-point or center-box prompt."""

import logging
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

from background_server.infrastructure.matting.base import MattingModel

logger = logging.getLogger(__name__)

# HuggingFace model IDs by variant (SAM 2.1 Hiera)
SAM2_HF_IDS = {
    "tiny": "facebook/sam2-hiera-tiny",
    "small": "facebook/sam2-hiera-small",
    "base_plus": "facebook/sam2-hiera-base-plus",
    "large": "facebook/sam2-hiera-large",
}


def _import_sam2():  # pragma: no cover
    """Lazy import of sam2; raises with clear message if not installed."""
    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        return SAM2ImagePredictor
    except ImportError as e:
        raise ImportError(
            "SAM 2 is not installed. Install with: pip install -e '.[sam2]' or pip install sam2 torch torchvision"
        ) from e


class SAM2Matting(MattingModel):
    """
    Single-person matting via SAM 2 image predictor.
    Supports center_point (single point at image center) or center_box (box around center).
    Mask selection: first returned mask or largest_area (pick mask with largest area).
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        variant: str = "large",
        device: str = "cuda",
        *,
        mask_selection: str = "largest_area",
        prompt_type: str = "center_point",
        box_ratio: float = 0.7,
    ) -> None:
        """
        Args:
            checkpoint_path: Path to .pt checkpoint, or None to load from HuggingFace.
            variant: Model size: tiny, small, base_plus, large (used for HuggingFace or config).
            device: "cuda" or "cpu".
            mask_selection: "first" or "largest_area" when multiple masks are returned.
            prompt_type: "center_point" (single point) or "center_box" (box around center).
            box_ratio: When prompt_type=center_box, box size as fraction of image (0.2--1.0).
        """
        SAM2ImagePredictor = _import_sam2()

        import torch
        # Use CPU when CUDA is requested but not available (e.g. CPU-only PyTorch build)
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning(
                "CUDA requested but not available (e.g. PyTorch not built with CUDA). Using CPU."
            )
            device = "cpu"
        self._device = torch.device("cuda" if device == "cuda" else "cpu")
        self._variant = variant.lower()
        self._mask_selection = mask_selection.lower()
        self._prompt_type = prompt_type.lower()
        self._box_ratio = float(box_ratio)

        if checkpoint_path and Path(checkpoint_path).is_file():
            self._predictor = self._load_from_checkpoint(SAM2ImagePredictor, checkpoint_path)
        else:
            hf_id = SAM2_HF_IDS.get(self._variant, SAM2_HF_IDS["large"])
            logger.info("Loading SAM 2 from HuggingFace: %s", hf_id)
            self._predictor = SAM2ImagePredictor.from_pretrained(hf_id)
            if device == "cuda":
                self._predictor.model.to(self._device)

        logger.info(
            "SAM 2 matting loaded (variant=%s, device=%s, prompt=%s, mask_selection=%s)",
            self._variant, device, self._prompt_type, self._mask_selection,
        )

    def _load_from_checkpoint(
        self, SAM2ImagePredictor: type, checkpoint_path: str | Path
    ) -> Any:  # pragma: no cover
        """Load predictor from local .pt checkpoint (requires build_sam2 + config)."""
        try:
            from sam2.build_sam import build_sam2
        except ImportError:
            raise ImportError(
                "Loading SAM 2 from local checkpoint requires sam2 package with build_sam2. "
                "Use HuggingFace (leave sam2_checkpoint empty) or install from source."
            ) from None
        # Config names in sam2 package: sam2.1_hiera_tiny -> sam2.1_hiera_t.yaml etc.
        config_names = {
            "tiny": "sam2.1_hiera_t.yaml",
            "small": "sam2.1_hiera_s.yaml",
            "base_plus": "sam2.1_hiera_b+.yaml",
            "large": "sam2.1_hiera_l.yaml",
        }
        config_name = config_names.get(self._variant, "sam2.1_hiera_l.yaml")
        try:
            import sam2
            pkg_root = Path(sam2.__file__).resolve().parent
            config_path = pkg_root / "configs" / "sam2.1" / config_name
            if not config_path.is_file():
                config_path = pkg_root / "configs" / "sam2.1" / "sam2.1_hiera_l.yaml"
            model_cfg = str(config_path)
        except Exception:
            model_cfg = f"configs/sam2.1/{config_name}"
        model = build_sam2(model_cfg, str(checkpoint_path))
        predictor = SAM2ImagePredictor(model)
        if self._device.type == "cuda":
            predictor.model.to(self._device)
        return predictor

    def process(
        self, frame: np.ndarray, recurrent_state: List[Any]
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        """
        Process one frame: segment object at center, return (fgr, pha, state).
        frame: RGB (H, W, 3) normalized 0-1 float.
        Returns fgr (1, 3, H, W), pha (1, 1, H, W), empty state.
        """
        import torch

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected frame (H, W, 3)")
        h, w = frame.shape[0], frame.shape[1]

        # SAM 2 set_image often expects uint8 0-255
        if frame.dtype == np.float32 or frame.dtype == np.float64:
            img_uint8 = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        else:
            img_uint8 = frame.astype(np.uint8)

        with torch.inference_mode(), torch.autocast(
            device_type="cuda" if self._device.type == "cuda" else "cpu",
            dtype=torch.bfloat16,
            enabled=(self._device.type == "cuda"),
        ):
            self._predictor.set_image(img_uint8)
            point_coords = None
            point_labels = None
            box = None
            if self._prompt_type == "center_box":
                # Box in XYXY (pixels), centered; box_ratio = fraction of w/h (e.g. 0.7 -> 70%)
                margin = (1.0 - self._box_ratio) / 2.0
                x_min = margin * w
                y_min = margin * h
                x_max = (1.0 - margin) * w
                y_max = (1.0 - margin) * h
                box = np.array([x_min, y_min, x_max, y_max], dtype=np.float32)
            else:
                # Center point (x, y) = (width/2, height/2); label 1 = foreground
                point_coords = np.array([[w / 2.0, h / 2.0]], dtype=np.float32)
                point_labels = np.array([1], dtype=np.int32)

            masks, scores, _ = self._predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box,
                multimask_output=True,
            )

        if masks is None or len(masks) == 0:
            # No mask: return empty foreground (all background)
            pha = np.zeros((1, 1, h, w), dtype=np.float32)
            fgr = np.zeros((1, 3, h, w), dtype=np.float32)
            return fgr, pha, []

        # Normalize each mask to numpy (H, W) and select by strategy
        def _to_numpy(m: Any) -> np.ndarray:
            out = m
            if hasattr(out, "cpu"):
                out = out.cpu().numpy()
            out = np.asarray(out, dtype=np.float32)
            if out.ndim == 3:
                out = out[0]
            return out

        mask_list = [_to_numpy(m) for m in masks]
        if self._mask_selection == "largest_area":
            # Pick mask with largest foreground area
            areas = [np.clip(m, 0, 1).sum() for m in mask_list]
            best_idx = int(np.argmax(areas))
            mask = mask_list[best_idx]
        else:
            mask = mask_list[0]

        if mask.shape != (h, w):
            import cv2
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = np.clip(mask, 0, 1)

        # pha: (1, 1, H, W)
        pha = mask[np.newaxis, np.newaxis, :, :].astype(np.float32)
        # fgr: frame * mask -> (1, 3, H, W)
        frame_chw = np.transpose(frame, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
        fgr = frame_chw * pha
        return fgr, pha, []

    def reset_state(self) -> None:
        """No recurrent state; no-op for API compatibility."""
        pass
