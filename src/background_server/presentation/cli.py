"""CLI: argparse, --config (path or preset) and overrides."""

import argparse
from pathlib import Path


CONFIG_PRESETS = ("ndi", "cam", "file")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Background matting NDI server")
    p.add_argument(
        "--config",
        type=str,
        default=None,
        metavar="PATH_OR_PRESET",
        help="Path to config file (TOML), or preset: ndi, cam, file (uses config.<preset>.toml). Default: config.toml",
    )
    return p.parse_args()


def resolve_config_path(config_arg: str | None, cwd: Path | None = None) -> Path:
    """
    Resolve config file path from CLI argument.
    If config_arg is None -> config.toml in cwd.
    If config_arg is 'ndi', 'cam', or 'file' -> config.<preset>.toml in cwd.
    Otherwise -> config_arg as file path.
    """
    base = cwd or Path.cwd()
    if config_arg is None:
        return base / "config.toml"
    if config_arg.strip().lower() in CONFIG_PRESETS:
        return base / f"config.{config_arg.strip().lower()}.toml"
    return Path(config_arg)
