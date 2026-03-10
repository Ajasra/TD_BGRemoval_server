"""Config loading from TOML file and env, validated with Pydantic."""

from pathlib import Path
from typing import List, Union

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from background_server.domain.types import (
    InputKind,
    MattingArchitecture,
    ModelVariant,
    OutputMode,
    ResolutionMode,
    SAM2Variant,
)

# Python 3.10: use tomli; 3.11+ has tomllib
try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore


class Config(BaseSettings):
    """Application config: TOML file + env overrides."""

    model_config = SettingsConfigDict(
        env_prefix="BG_",
        extra="ignore",
        str_strip_whitespace=True,
    )

    input_type: InputKind = InputKind.NDI
    ndi_source_name: str = Field(default="", description="NDI source name when input_type=ndi")
    camera_index: int = Field(default=0, ge=0, description="Camera index when input_type=camera")

    # File mode (input_type = "file"): watch folder, run matting, save combined image (original | mask)
    file_input_folder: str = Field(default="input", description="Folder to watch for images when input_type=file")
    file_output_folder: str = Field(default="output", description="Folder to save combined images when input_type=file")
    file_check_interval_sec: float = Field(default=5.0, ge=0.5, le=300.0, description="Seconds between folder checks when input_type=file")
    file_remove_after_process: bool = Field(default=True, description="Remove input file after successful process to avoid reprocessing")

    # Matting backend: "rvm" (default) or "sam2"
    matting_architecture: MattingArchitecture = MattingArchitecture.RVM

    model_path: str = Field(default="models/rvm_mobilenetv3_fp16.onnx")
    model_type: str = Field(default="onnx", pattern="^(onnx|pytorch)$")
    model_variant: ModelVariant = ModelVariant.MOBILENETV3

    # SAM 2 options (used when matting_architecture = "sam2")
    sam2_checkpoint: str = Field(default="", description="Path to .pt checkpoint or empty for HuggingFace")
    sam2_variant: SAM2Variant = Field(default=SAM2Variant.LARGE)
    sam2_prompt: str = Field(
        default="center_point",
        pattern="^(center_point|center_box)$",
        description="Prompt: center_point (single point) or center_box (box around center)",
    )
    sam2_mask_selection: str = Field(
        default="largest_area",
        pattern="^(first|largest_area)$",
        description="Which mask to use when multiple: first or largest_area",
    )
    sam2_box_ratio: float = Field(
        default=0.7,
        ge=0.2,
        le=1.0,
        description="When sam2_prompt=center_box: box size as fraction of image (0.7 = 70% of width/height)",
    )

    output_ndi_name: str = Field(default="BackgroundMatting-Output")
    # Output: "composite" (person on background) or "mask" (alpha only, B&W with gradients)
    output_mode: OutputMode = Field(default=OutputMode.COMPOSITE)
    # Forced output resolution (NDI sender). Always used.
    output_width: int = Field(default=1920, ge=1, le=7680)
    output_height: int = Field(default=1080, ge=1, le=4320)
    # How to handle input resolution before matting.
    # - fit: use input_width/input_height with crop/pad (no stretch)
    # - original: keep original resolution/aspect, ignore input_width/input_height
    resolution_mode: ResolutionMode = Field(default=ResolutionMode.FIT)
    # Forced input resolution. When resolution_mode=fit, resize every frame to this
    # before matting. 0 = use source resolution.
    input_width: int = Field(default=0, ge=0, le=7680)
    input_height: int = Field(default=0, ge=0, le=4320)
    downsample_ratio: float = Field(default=0.25, ge=0.1, le=1.0)
    background: Union[str, List[float]] = Field(default="green")
    device: str = Field(default="cuda", pattern="^(cuda|cpu)$")

    input_retry_delay_sec: float = Field(default=5.0, ge=1.0, le=60.0)
    input_retry_log_interval: int = Field(default=6, ge=1, le=100)
    # Consecutive no-frame count before reconnecting (avoids reconnect on first NDI frame delay)
    input_no_frame_reconnect_after: int = Field(default=60, ge=1, le=600)

    # When true, draw current framerate at top-left of output (for debugging)
    debug: bool = Field(default=False)

    @field_validator("background", mode="before")
    @classmethod
    def parse_background(cls, v: object) -> Union[str, List[float]]:
        if isinstance(v, str):
            return v.strip().lower()
        if isinstance(v, list) and len(v) == 3:
            return [float(x) for x in v]
        return "green"

    @field_validator(
        "input_type", "model_variant", "matting_architecture", "sam2_variant",
        "sam2_prompt", "sam2_mask_selection", "output_mode", "resolution_mode",
        mode="before",
    )
    @classmethod
    def lower_str(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip().lower()
        return v


def load_config(config_path: Path) -> Config:
    """Load config from a TOML file; env vars (BG_*) override."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "rb") as f:
        data = tomllib.load(f)

    # BaseSettings: constructor kwargs + env (BG_*) override
    return Config(**data)
