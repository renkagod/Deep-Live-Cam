"""Centralized platform + accelerator detection.

Imported once at startup to expose typed flags the rest of the codebase
can branch on without re-querying `platform`, `torch.cuda`, or
`onnxruntime.get_available_providers()` repeatedly.

The banner printed by :func:`print_banner` is the single user-facing
report of which code path the app will take.
"""
from __future__ import annotations

import platform as _platform
import sys
from pathlib import Path
from typing import List, Tuple

IS_WINDOWS: bool = _platform.system() == "Windows"
IS_MACOS: bool = _platform.system() == "Darwin"
IS_LINUX: bool = _platform.system() == "Linux"
IS_APPLE_SILICON: bool = IS_MACOS and _platform.machine() == "arm64"


def _detect_torch_cuda() -> bool:
    try:
        import torch  # noqa: WPS433 — local import, avoid hard dep at module load
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _detect_onnx_providers() -> List[str]:
    try:
        import onnxruntime
        return list(onnxruntime.get_available_providers())
    except Exception:
        return []


HAS_TORCH_CUDA: bool = _detect_torch_cuda()
ONNX_PROVIDERS: List[str] = _detect_onnx_providers()
HAS_CUDA_PROVIDER: bool = "CUDAExecutionProvider" in ONNX_PROVIDERS
HAS_COREML_PROVIDER: bool = "CoreMLExecutionProvider" in ONNX_PROVIDERS
HAS_DML_PROVIDER: bool = "DmlExecutionProvider" in ONNX_PROVIDERS
HAS_OPENVINO_PROVIDER: bool = "OpenVINOExecutionProvider" in ONNX_PROVIDERS

# OpenVINO execution-provider config shared by every ONNX session builder.
# AUTO:GPU,NPU,CPU lets OpenVINO pick the best available device in priority
# order (Intel GPU → NPU → CPU).
OPENVINO_PROVIDER_CONFIG = (
    "OpenVINOExecutionProvider",
    {"device_type": "AUTO:GPU,NPU,CPU"},
)

# TensorRT builds an engine per model the first time it sees it (minutes for
# the 400 MB HyperSwap models) and keeps it here, so later starts load in
# seconds. fp16 differs from CUDA fp32 by ~0.05/255 per pixel on HyperSwap.
TRT_CACHE_DIR = str(Path(__file__).resolve().parent.parent / "models" / "trt_cache")


def with_cuda_fallback(providers: List[str]) -> List[str]:
    """TensorRT runs only the nodes it supports and hands the rest to the
    next provider; put CUDA right after it so that isn't the CPU."""
    trt, cuda = "TensorrtExecutionProvider", "CUDAExecutionProvider"
    if trt in providers and cuda not in providers and cuda in ONNX_PROVIDERS:
        providers = list(providers)
        providers.insert(providers.index(trt) + 1, cuda)
    return providers


def tensorrt_provider_config(cuda_graph: bool = False, fp16: bool = True) -> Tuple[str, dict]:
    """TensorRT EP options. ``cuda_graph`` only for sessions run through a
    fixed io binding (CUDA graphs replay the same device buffers). ``fp16``
    off for models that break in half precision; their engines get their own
    cache prefix so an fp16 engine of the same model is never picked up."""
    opts = {
        "trt_fp16_enable": fp16,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": TRT_CACHE_DIR,
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": TRT_CACHE_DIR,
    }
    if not fp16:
        opts["trt_engine_cache_prefix"] = "fp32"
    if cuda_graph:
        opts["trt_cuda_graph_enable"] = True
    return ("TensorrtExecutionProvider", opts)


def camera_backends() -> List[Tuple[int, int]]:
    """Return an ordered list of ``(device_index, cv2_backend)`` attempts.

    Windows prefers MSMF (60fps capable) with DirectShow as fallback.
    macOS/Linux use the default backend (AVFoundation / V4L2).
    """
    import cv2
    if IS_WINDOWS:
        return [
            (0, cv2.CAP_MSMF),
            (0, cv2.CAP_DSHOW),
            (0, cv2.CAP_ANY),
        ]
    return [(0, cv2.CAP_ANY)]


def accelerator_label() -> str:
    if HAS_CUDA_PROVIDER:
        return "CUDA (NVIDIA)"
    if IS_APPLE_SILICON and HAS_COREML_PROVIDER:
        return "CoreML (Apple Neural Engine)"
    if HAS_COREML_PROVIDER:
        return "CoreML"
    if HAS_OPENVINO_PROVIDER:
        return "OpenVINO (Intel)"
    if HAS_DML_PROVIDER:
        return "DirectML"
    return "CPU"


def print_banner() -> None:
    """Print a one-line summary of the platform + accelerator selection."""
    os_label = f"{_platform.system()} {_platform.machine()}"
    print(
        f"[platform] {os_label} | python {sys.version.split()[0]} | "
        f"accelerator: {accelerator_label()} | providers: {ONNX_PROVIDERS}",
        flush=True,
    )
