"""RVM inference via ONNX Runtime (GPU by default, io_binding for recurrent state)."""

import logging
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from background_server.infrastructure.matting.base import MattingModel

logger = logging.getLogger(__name__)

# Output names for RVM ONNX model
OUTPUT_NAMES = ["fgr", "pha", "r1o", "r2o", "r3o", "r4o"]


class RVMOnnx(MattingModel):
    """
    Robust Video Matting via ONNX Runtime.
    Keeps recurrent states on GPU when using CUDA for minimal transfer.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda",
        downsample_ratio: float = 0.25,
    ) -> None:
        self.model_path = Path(model_path)
        self.downsample_ratio = downsample_ratio
        self._session: Optional[ort.InferenceSession] = None
        self._io: Optional[ort.IOBinding] = None
        self._rec: List[Any] = []
        self._use_gpu = device == "cuda"
        self._dtype = np.float32  # Set after loading (fp16 or fp32 model)
        self._create_session()

    def _create_session(self) -> None:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        if self._use_gpu:
            # Load CUDA/cuDNN/cublas DLLs from NVIDIA site-packages before creating session
            # (fixes "cublasLt64_12.dll is missing" when only onnxruntime-gpu[cuda,cudnn] is installed)
            try:
                ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory="")
            except Exception as e:
                logger.debug("preload_dlls skipped or failed: %s", e)

        # CUDA provider options: max workspace helps cuDNN pick better (e.g. tensor core) algorithms for fp16
        cuda_options = (
            ("CUDAExecutionProvider", {"cudnn_conv_use_max_workspace": "1"})
            if self._use_gpu
            else None
        )
        providers = (
            [cuda_options, "CPUExecutionProvider"] if cuda_options else ["CPUExecutionProvider"]
        )
        try:
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=ort.SessionOptions(),
                providers=providers,
            )
        except Exception as e:
            if self._use_gpu:
                logger.warning("CUDA provider failed, falling back to CPU: %s", e)
                self._session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=ort.SessionOptions(),
                    providers=["CPUExecutionProvider"],
                )
                self._use_gpu = False
            else:
                raise

        # Infer input dtype from model (first input is 'src')
        src_meta = self._session.get_inputs()[0]
        self._dtype = np.float16 if "float16" in str(src_meta.type).lower() else np.float32
        actual_provider = self._session.get_providers()[0]
        self._use_gpu = actual_provider == "CUDAExecutionProvider"
        logger.info("RVM ONNX loaded: %s, dtype=%s, provider=%s", self.model_path.name, self._dtype, actual_provider)

        self._io = self._session.io_binding()
        self._init_recurrent_state()

    def _init_recurrent_state(self) -> None:
        if self._use_gpu:
            rec_zero = np.zeros([1, 1, 1, 1], dtype=self._dtype)
            self._rec = [
                ort.OrtValue.ortvalue_from_numpy(rec_zero, "cuda"),
                ort.OrtValue.ortvalue_from_numpy(rec_zero.copy(), "cuda"),
                ort.OrtValue.ortvalue_from_numpy(rec_zero.copy(), "cuda"),
                ort.OrtValue.ortvalue_from_numpy(rec_zero.copy(), "cuda"),
            ]
            self._downsample_ratio_ort = ort.OrtValue.ortvalue_from_numpy(
                np.asarray([self.downsample_ratio], dtype=np.float32), "cuda"
            )
        else:
            self._rec = [np.zeros([1, 1, 1, 1], dtype=self._dtype) for _ in range(4)]
            self._downsample_ratio_ort = np.asarray([self.downsample_ratio], dtype=np.float32)

        for name in OUTPUT_NAMES:
            self._io.bind_output(name, "cuda" if self._use_gpu else "cpu")

    def process(
        self, frame: np.ndarray, recurrent_state: List[Any]
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        """
        Process one frame. frame: RGB (H, W, 3) normalized 0-1, float32 or float16.
        Returns (foreground, alpha, new_recurrent_state) as numpy; state is kept internally.
        """
        if self._session is None or self._io is None:
            raise RuntimeError("RVM ONNX session not initialized")

        # Frame to [1, 3, H, W], correct dtype
        if frame.ndim == 3:
            src = np.transpose(frame, (2, 0, 1))[np.newaxis, ...].astype(self._dtype)
        else:
            src = frame.astype(self._dtype)

        if self._use_gpu:
            self._io.bind_cpu_input("src", src)
            self._io.bind_ortvalue_input("r1i", self._rec[0])
            self._io.bind_ortvalue_input("r2i", self._rec[1])
            self._io.bind_ortvalue_input("r3i", self._rec[2])
            self._io.bind_ortvalue_input("r4i", self._rec[3])
            self._io.bind_ortvalue_input("downsample_ratio", self._downsample_ratio_ort)
            self._session.run_with_iobinding(self._io)
            outputs = self._io.get_outputs()
            fgr = outputs[0].numpy()
            pha = outputs[1].numpy()
            self._rec = list(outputs[2:6])
        else:
            feeds = {
                "src": src,
                "r1i": self._rec[0],
                "r2i": self._rec[1],
                "r3i": self._rec[2],
                "r4i": self._rec[3],
                "downsample_ratio": np.asarray([self.downsample_ratio], dtype=np.float32),
            }
            outs = self._session.run(OUTPUT_NAMES, feeds)
            fgr, pha = outs[0], outs[1]
            self._rec = list(outs[2:6])

        return fgr, pha, self._rec

    def reset_state(self) -> None:
        """Reset recurrent state (e.g. after source change or error)."""
        self._init_recurrent_state()
