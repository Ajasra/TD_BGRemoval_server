"""Pipeline: input -> matting -> output. Retry on input loss; never crash."""

import logging
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

from background_server.config import load_config
from background_server.domain.types import InputKind, MattingArchitecture, OutputMode, ResolutionMode
from background_server.infrastructure.input.base import FrameSource
from background_server.infrastructure.input.camera_source import CameraSource
from background_server.infrastructure.input.ndi_source import create_ndi_source, is_ndi_available
from background_server.infrastructure.output.ndi_sink import NDISink
from background_server.infrastructure.matting.base import MattingModel
from background_server.infrastructure.matting.rvm_onnx import RVMOnnx
from background_server.infrastructure.matting.sam2_matting import SAM2Matting

logger = logging.getLogger(__name__)

# Image extensions accepted in file input mode
FILE_INPUT_EXTENSIONS = (".png", ".jpg", ".jpeg")
FILE_VIDEO_EXTENSIONS = (".mp4", ".avi")
FILE_WATCH_EXTENSIONS = FILE_INPUT_EXTENSIONS + FILE_VIDEO_EXTENSIONS

# Green screen default (R, G, B) 0-1
GREEN_BG = np.array([0.47, 1.0, 0.6], dtype=np.float32)


def _composite(fgr: np.ndarray, pha: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Composite foreground and alpha over background. All 0-1; return RGB (H,W,3) 0-1."""
    # fgr (1, 3, H, W), pha (1, 1, H, W) from RVM
    if fgr.ndim == 4:
        fgr = fgr[0]  # (3, H, W)
        pha = pha[0]  # (1, H, W)
    fgr = np.transpose(fgr, (1, 2, 0))  # (H, W, 3)
    pha = np.transpose(pha, (1, 2, 0))   # (H, W, 1)
    bg = np.asarray(bg, dtype=np.float32).reshape(1, 1, 3)
    com = fgr * pha + bg * (1 - pha)
    return np.clip(com, 0, 1).astype(np.float32)


def _background_array(config) -> np.ndarray:
    if isinstance(config.background, list):
        return np.array(config.background, dtype=np.float32)
    if config.background == "green":
        return GREEN_BG
    return GREEN_BG


def _resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize frame to (height, width). Uses cv2.INTER_LINEAR."""
    import cv2
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def _fit_frame_cover(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Fit frame to exact (height, width) using cover mode: scale so frame covers the target
    (no letterboxing), then center-crop to (height, width). Preserves aspect ratio.
    """
    import cv2
    h, w = frame.shape[0], frame.shape[1]
    if w == width and h == height:
        return frame.copy()
    scale = max(width / w, height / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    scaled = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    # Center-crop to (height, width)
    x0 = (new_w - width) // 2
    y0 = (new_h - height) // 2
    return scaled[y0 : y0 + height, x0 : x0 + width].copy()


def _fit_frame_to_resolution(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Fit frame to exact (height, width): center-crop if larger, black padding if smaller.
    Does not stretch. Returns array of shape (height, width, 3) with same dtype as frame.
    """
    h, w = frame.shape[0], frame.shape[1]
    crop_h, crop_w = min(h, height), min(w, width)
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    cropped = frame[y0 : y0 + crop_h, x0 : x0 + crop_w].copy()
    if crop_h == height and crop_w == width:
        return cropped
    out = np.zeros((height, width, frame.shape[2]), dtype=frame.dtype)
    pad_top = (height - crop_h) // 2
    pad_left = (width - crop_w) // 2
    out[pad_top : pad_top + crop_h, pad_left : pad_left + crop_w, :] = cropped
    return out


def _draw_fps(frame_rgb: np.ndarray, fps: float) -> None:
    """Draw framerate at top-left of frame (RGB uint8). Modifies frame in place."""
    import cv2
    text = f"{fps:.1f} fps"
    # Frame is RGB; cv2.putText writes (B,G,R) into channels, so (0,255,0) = green
    color = (0, 255, 0)
    cv2.putText(
        frame_rgb, text, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA,
    )


def _alpha_to_mask_frame(pha: np.ndarray) -> np.ndarray:
    """Convert alpha (1,1,H,W) or (1,H,W) to RGB grayscale (H,W,3) uint8. Preserves gradients."""
    if pha.ndim == 4:
        pha = pha[0, 0]  # (H, W)
    elif pha.ndim == 3:
        pha = pha[0]  # (H, W)
    pha = np.clip(pha, 0, 1).astype(np.float32)
    # Replicate to 3 channels so NDI gets standard RGB (B&W with gradients)
    mask_rgb = np.stack([pha, pha, pha], axis=-1)
    return (mask_rgb * 255).astype(np.uint8)


def _create_video_writer(out_path: Path, width: int, height: int, fps: float):
    """
    Create OpenCV VideoWriter with sane defaults on Windows.
    Prefer widely available codecs (mp4v/XVID) and only try H.264
    variants last to avoid OpenH264 DLL issues.
    Returns the writer or None if creation failed.
    """
    import cv2

    fourcc_candidates = [
        ("mp4v", "MPEG-4 (mp4v)"),
        ("XVID", "Xvid"),
        ("avc1", "H.264 (avc1)"),
        ("H264", "H.264"),
        ("X264", "H.264 (x264)"),
    ]
    for fourcc_str, codec_name in fourcc_candidates:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if writer.isOpened():
            logger.info("Video writer created for %s with codec %s", out_path, codec_name)
            return writer
        writer.release()
    logger.error("Could not create video writer for %s (tried H.264 and fallbacks)", out_path)
    return None


def _process_image_file(path: Path, output_dir: Path, config, matting: MattingModel) -> bool:
    """Process a single image file and save combined PNG (original | mask). Returns True on success."""
    import cv2

    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        logger.warning("Could not read image: %s", path)
        return False
    frame = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if frame.dtype == np.uint8:
        frame = frame.astype(np.float32) / 255.0
    if (
        config.resolution_mode == ResolutionMode.FIT
        and config.input_width > 0
        and config.input_height > 0
    ):
        frame = _fit_frame_to_resolution(frame, config.input_width, config.input_height)
    fgr, pha, _ = matting.process(frame, [])
    original_uint8 = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
    if config.output_mode == OutputMode.MASK:
        right_uint8 = _alpha_to_mask_frame(pha)
    else:
        bg = _background_array(config)
        com = _composite(fgr, pha, bg)
        right_uint8 = (np.clip(com, 0, 1) * 255).astype(np.uint8)
    if (
        right_uint8.shape[0] != original_uint8.shape[0]
        or right_uint8.shape[1] != original_uint8.shape[1]
    ):
        right_uint8 = _resize_frame(right_uint8, original_uint8.shape[1], original_uint8.shape[0])
    combined = np.concatenate([original_uint8, right_uint8], axis=1)
    out_path = output_dir / (path.stem + "_combined.png")
    if not cv2.imwrite(str(out_path), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)):
        logger.error("Failed to write image output: %s", out_path)
        return False
    logger.info("Saved %s", out_path)
    return True


def _process_video_file(path: Path, output_dir: Path, config, matting: MattingModel) -> bool:
    """
    Process a single video file and save two MP4 videos:
    <name>.orig.mp4 (original) and <name>.mask.mp4 (alpha mask).
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        logger.warning("Could not open video: %s", path)
        return False

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    bg = _background_array(config)
    orig_writer = None
    mask_writer = None
    processed_frames = 0
    last_logged_percent = -1.0
    start_time = time.perf_counter()

    try:
        while True:
            ret, bgr = cap.read()
            if not ret or bgr is None:
                break
            frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if frame.dtype == np.uint8:
                frame = frame.astype(np.float32) / 255.0
            if (
                config.resolution_mode == ResolutionMode.FIT
                and config.input_width > 0
                and config.input_height > 0
            ):
                frame = _fit_frame_to_resolution(frame, config.input_width, config.input_height)
            fgr, pha, _ = matting.process(frame, [])
            original_uint8 = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
            if config.output_mode == OutputMode.MASK:
                right_uint8 = _alpha_to_mask_frame(pha)
            else:
                com = _composite(fgr, pha, bg)
                right_uint8 = (np.clip(com, 0, 1) * 255).astype(np.uint8)
            if (
                right_uint8.shape[0] != original_uint8.shape[0]
                or right_uint8.shape[1] != original_uint8.shape[1]
            ):
                right_uint8 = _resize_frame(
                    right_uint8, original_uint8.shape[1], original_uint8.shape[0]
                )

            if orig_writer is None or mask_writer is None:
                height, width = original_uint8.shape[0], original_uint8.shape[1]
                orig_out_path = output_dir / f"{path.stem}.orig.mp4"
                mask_out_path = output_dir / f"{path.stem}.mask.mp4"
                orig_writer = _create_video_writer(orig_out_path, width, height, fps)
                mask_writer = _create_video_writer(mask_out_path, width, height, fps)
                if orig_writer is None or mask_writer is None:
                    logger.error("Aborting video processing for %s due to writer creation failure", path)
                    break

            orig_writer.write(cv2.cvtColor(original_uint8, cv2.COLOR_RGB2BGR))
            mask_writer.write(cv2.cvtColor(right_uint8, cv2.COLOR_RGB2BGR))
            processed_frames += 1

            if total_frames > 0:
                percent = (processed_frames / total_frames) * 100.0
                if percent - last_logged_percent >= 5.0 or last_logged_percent < 0.0:
                    # logger.info(
                    #     "Processing video %s: %d/%d frames (%.1f%%)",
                    #     path.name,
                    #     processed_frames,
                    #     total_frames,
                    #     percent,
                    # )
                    last_logged_percent = percent
            else:
                if processed_frames % 50 == 1:
                    logger.info("Processing video %s: %d frames processed", path.name, processed_frames)
    finally:
        cap.release()
        if orig_writer is not None:
            orig_writer.release()
            logger.info("Saved original video for %s", path)
        if mask_writer is not None:
            mask_writer.release()
            logger.info("Saved mask video for %s", path)

    end_time = time.perf_counter()
    duration = max(end_time - start_time, 0.0)

    if processed_frames == 0 or orig_writer is None or mask_writer is None:
        logger.error("No frames processed for video %s", path)
        return False

    fps_effective = processed_frames / duration if duration > 0 else 0.0
    logger.info(
        "Finished processing video %s: %d frames in %.2fs (%.2f fps)",
        path,
        processed_frames,
        duration,
        fps_effective,
    )
    return True


def _create_matting(config, config_path: Path) -> MattingModel:
    """Create matting backend from config (RVM or SAM 2). Paths resolved relative to config file."""
    base_dir = config_path.parent
    if config.matting_architecture == MattingArchitecture.RVM:
        model_path = Path(config.model_path)
        if not model_path.is_absolute():
            model_path = base_dir / model_path
        return RVMOnnx(
            model_path=str(model_path),
            device=config.device,
            downsample_ratio=config.downsample_ratio,
        )
    if config.matting_architecture == MattingArchitecture.SAM2:
        checkpoint = config.sam2_checkpoint.strip() or None
        if checkpoint:
            cp = Path(checkpoint)
            if not cp.is_absolute():
                cp = base_dir / checkpoint
            checkpoint = str(cp)
        else:
            # Prefer local checkpoint from scripts/download_sam2_ckpts.py (no HuggingFace hub needed)
            default_path = base_dir / "models" / f"sam2.1_hiera_{config.sam2_variant.value}.pt"
            if default_path.is_file():
                checkpoint = str(default_path)
        return SAM2Matting(
            checkpoint_path=checkpoint,
            variant=config.sam2_variant.value,
            device=config.device,
            mask_selection=config.sam2_mask_selection,
            prompt_type=config.sam2_prompt,
            box_ratio=config.sam2_box_ratio,
        )
    raise ValueError(f"Unknown matting_architecture: {config.matting_architecture}")


def _run_file_pipeline(config, config_path: Path, matting: MattingModel) -> None:
    """
    File mode: poll input folder, run matting on first image or video found.
    Images: save combined PNG (original | mask). Videos: save two MP4 files
    (<name>.orig.mp4 and <name>.mask.mp4). No NDI. Runs until KeyboardInterrupt.
    """
    import cv2

    base_dir = config_path.parent
    input_dir = Path(config.file_input_folder)
    if not input_dir.is_absolute():
        input_dir = base_dir / config.file_input_folder
    output_dir = Path(config.file_output_folder)
    if not output_dir.is_absolute():
        output_dir = base_dir / config.file_output_folder

    if not input_dir.is_dir():
        logger.error("File input folder does not exist: %s", input_dir)
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "File mode: watching %s, output %s, check every %.1fs",
        input_dir, output_dir, config.file_check_interval_sec,
    )

    while True:
        try:
            time.sleep(config.file_check_interval_sec)
            files = [
                f for f in input_dir.iterdir()
                if f.is_file() and f.suffix.lower() in FILE_WATCH_EXTENSIONS
            ]
            if not files:
                continue
            path = sorted(files)[0]
            suffix = path.suffix.lower()
            if suffix in FILE_VIDEO_EXTENSIONS:
                ok = _process_video_file(path, output_dir, config, matting)
            else:
                ok = _process_image_file(path, output_dir, config, matting)
            if ok and config.file_remove_after_process:
                time.sleep(0.5)
                path.unlink(missing_ok=True)
        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.exception("File processing error: %s", e)
            time.sleep(1.0)


def _create_frame_source(config):
    """Create frame source (NDI or camera). Returns None if not available (retry later)."""
    if config.input_type == InputKind.NDI:
        if not config.ndi_source_name:
            logger.warning("input_type=ndi but ndi_source_name is empty")
            return None
        return create_ndi_source(config.ndi_source_name)
    if config.input_type == InputKind.CAMERA:
        cam = CameraSource(
            camera_index=config.camera_index,
            width=1920,
            height=1080,
            fps=30.0,
        )
        if cam._cap is None or not cam._cap.isOpened():
            cam.close()
            return None
        return cam
    return None


def run_pipeline(config_path: Path) -> None:
    """Load config and run the matting pipeline with input retry and error handling."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    # Suppress verbose third-party loggers (e.g. SAM2 "Computing image embeddings...")
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("background_server").setLevel(logging.INFO)
    config = load_config(config_path)
    logger.info(
        "Config loaded: input_type=%s, device=%s, output_mode=%s",
        config.input_type, config.device, config.output_mode.value,
    )

    # Matting model (RVM or SAM 2)
    try:
        matting = _create_matting(config, config_path)
    except FileNotFoundError as e:
        logger.error("Model not found: %s. Run scripts/download_models.py or scripts/download_sam2_ckpts.py", e)
        sys.exit(1)
    except Exception as e:
        logger.exception("Failed to load matting model: %s", e)
        sys.exit(1)

    if config.input_type == InputKind.FILE:
        _run_file_pipeline(config, config_path, matting)
        logger.info("Pipeline stopped")
        os._exit(0)

    # NDI/camera modes require ndi-python for output. Fail fast with clear message.
    if not is_ndi_available():
        logger.error(
            "NDI is required for ndi/camera modes but ndi-python is not installed. "
            "For file-only processing use --config file. "
            "For full install: uv sync --extra ndi"
        )
        sys.exit(1)

    bg = _background_array(config)
    retry_count = 0
    shutdown = False

    while not shutdown:
        source: Optional[FrameSource] = None
        sink: Optional[NDISink] = None
        try:
            source = _create_frame_source(config)
            if source is None:
                retry_count += 1
                if retry_count % config.input_retry_log_interval == 1:
                    logger.warning(
                        "Input not available (NDI source or camera), retrying in %.0fs...",
                        config.input_retry_delay_sec,
                    )
                time.sleep(config.input_retry_delay_sec)
                continue
            retry_count = 0
            logger.info("Input source connected")
            if config.input_width > 0 and config.input_height > 0:
                logger.info("Forced input resolution: %dx%d", config.input_width, config.input_height)
            logger.info("Forced output resolution: %dx%d", config.output_width, config.output_height)
            # Always use config output resolution so NDI sender is deterministic
            sink = NDISink(
                name=config.output_ndi_name,
                width=config.output_width,
                height=config.output_height,
                fps=source.fps,
            )
            if not sink.start():
                if hasattr(source, "close"):
                    source.close()
                time.sleep(config.input_retry_delay_sec)
                continue

            # Frame loop: tolerate consecutive no-frames (NDI often needs a moment after connect)
            no_frame_count = 0
            fps_timestamps: deque = deque(maxlen=30)  # for debug FPS
            while True:
                try:
                    frame = source.next_frame()
                    if frame is None:
                        no_frame_count += 1
                        if no_frame_count >= config.input_no_frame_reconnect_after:
                            logger.warning(
                                "Input returned no frame %d times; reconnecting...",
                                no_frame_count,
                            )
                            break
                        continue
                    no_frame_count = 0
                    # Force input resolution from config if set: cover mode (scale to fill, then crop)
                    if config.input_width > 0 and config.input_height > 0:
                        if frame.shape[1] != config.input_width or frame.shape[0] != config.input_height:
                            frame = _fit_frame_cover(frame, config.input_width, config.input_height)
                    # Normalize to 0-1 if uint8
                    if frame.dtype == np.uint8:
                        frame = frame.astype(np.float32) / 255.0
                    fgr, pha, _ = matting.process(frame, [])
                    if config.output_mode == OutputMode.MASK:
                        out_uint8 = _alpha_to_mask_frame(pha)
                    else:
                        com = _composite(fgr, pha, bg)
                        out_uint8 = (np.clip(com, 0, 1) * 255).astype(np.uint8)
                    # Resize to config output resolution before send so NDI always gets exact size
                    if out_uint8.shape[0] != config.output_height or out_uint8.shape[1] != config.output_width:
                        out_uint8 = _resize_frame(out_uint8, config.output_width, config.output_height)
                    if config.debug:
                        fps_timestamps.append(time.perf_counter())
                        if len(fps_timestamps) >= 2:
                            span = fps_timestamps[-1] - fps_timestamps[0]
                            fps = (len(fps_timestamps) - 1) / span if span > 0 else 0.0
                        else:
                            fps = 0.0
                        _draw_fps(out_uint8, fps)
                    if not sink.send(out_uint8):
                        logger.debug("NDI send failed once; continuing")
                except KeyboardInterrupt:
                    shutdown = True
                    break
                except Exception as e:
                    logger.exception("Frame processing error: %s", e)
                    if "recurrent" in str(e).lower() or "shape" in str(e).lower():
                        matting.reset_state()
                    time.sleep(0.1)
        except KeyboardInterrupt:
            shutdown = True
        finally:
            if source is not None:
                if hasattr(source, "close"):
                    source.close()
            if sink is not None:
                sink.close()

    logger.info("Pipeline stopped")
    # Force exit immediately; ndi.destroy() can block on NDI threads, so skip it—
    # source/sink are already closed in finally; OS will clean up on exit.
    os._exit(0)
