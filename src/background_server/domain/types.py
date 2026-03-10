"""Domain types: input kind, config-related enums."""

from enum import Enum


class InputKind(str, Enum):
    """Video input source type."""

    NDI = "ndi"
    CAMERA = "camera"
    FILE = "file"


class ModelVariant(str, Enum):
    """RVM model variant."""

    MOBILENETV3 = "mobilenetv3"
    RESNET50 = "resnet50"


class MattingArchitecture(str, Enum):
    """Matting backend: RVM or SAM 2."""

    RVM = "rvm"
    SAM2 = "sam2"


class SAM2Variant(str, Enum):
    """SAM 2.1 Hiera model size."""

    TINY = "tiny"
    SMALL = "small"
    BASE_PLUS = "base_plus"
    LARGE = "large"


class OutputMode(str, Enum):
    """What to send over NDI: composited image or alpha mask only."""

    COMPOSITE = "composite"  # Person on background (e.g. green screen)
    MASK = "mask"  # Black-and-white alpha mask with gradients (for matting on receiver)


class ResolutionMode(str, Enum):
    """How to handle input resolution before matting."""

    FIT = "fit"  # Fit to configured input_width/height with crop/pad (no stretch)
    ORIGINAL = "original"  # Keep source resolution and aspect (no scaling)
