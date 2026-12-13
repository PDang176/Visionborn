"""PyTorch compute device selection, synchronization, memory cleanup & hardware logging.

Every module that runs PyTorch asks get_device() where to run, so the same code uses CUDA on
Windows, the Apple Silicon GPU (MPS) on a Mac, and the CPU anywhere else.
"""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/utils/device.py is a library module and can't be run on its own. "
                     "Import it (from src.utils.device import ...) or run a script in scripts/.")

import contextlib
import gc
import os
import platform
import warnings
from typing import Any, ContextManager

import psutil

# Also set in src/__init__.py, which normally runs first; repeated here in case this module is
# loaded on its own. It only takes effect if torch has not been imported yet.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402  (must follow the environment variable above)


def get_device(preferred: str | None = None) -> torch.device:
    """
    Resolves the active PyTorch compute device.

    Priority when preferred is None or 'auto': CUDA -> MPS -> CPU.
    """
    if preferred and preferred.lower() != "auto":
        req = preferred.lower()
        if req.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{preferred}', but CUDA is not available.")
        if req == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Requested device 'mps', but Apple MPS is not available.")
        device = torch.device(req)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if device.type == "mps" and not mps_fallback_enabled():
        warnings.warn(
            "Using Apple MPS without PYTORCH_ENABLE_MPS_FALLBACK=1: an op with no MPS kernel will "
            "raise instead of running on the CPU. It must be set before torch is first imported.",
            RuntimeWarning,
            stacklevel=2,
        )
    return device


def mps_fallback_enabled() -> bool:
    """True if ops missing an MPS kernel fall back to the CPU (PYTORCH_ENABLE_MPS_FALLBACK=1)."""
    return os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in ("", "0")


def supports_fp16(device: torch.device | str) -> bool:
    """Whether half-precision inference is used on this device. Only CUDA: MPS and CPU run FP32
    (benchmark.yaml's runtime.use_fp16 falls back to FP32 there)."""
    dev = torch.device(device) if isinstance(device, str) else device
    return dev.type == "cuda"


def autocast(device: torch.device | str, use_fp16: bool) -> ContextManager:
    """FP16 autocast on devices that support it, otherwise a no-op (full FP32)."""
    dev = torch.device(device) if isinstance(device, str) else device
    if use_fp16 and supports_fp16(dev):
        return torch.autocast(device_type=dev.type, dtype=torch.float16)
    return contextlib.nullcontext()


def sync_device(device: torch.device | str | None = None) -> None:
    """
    Blocks until all queued GPU operations finish.
    Call immediately before starting and stopping benchmark timers.
    """
    if device is None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.synchronize()
        return

    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def clear_memory(device: torch.device | str | None = None) -> None:
    """Runs Python GC and clears GPU allocator cache between model benchmarks."""
    gc.collect()
    if device is not None:
        dev_type = torch.device(device).type
    elif torch.cuda.is_available():
        dev_type = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # Same CUDA -> MPS -> CPU order as get_device/sync_device, so a Mac frees its GPU cache too
        dev_type = "mps"
    else:
        dev_type = "cpu"
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    elif dev_type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def get_hardware_info(device: torch.device | None = None) -> dict[str, Any]:
    """Returns a serializable dictionary of host and GPU specs for benchmark logs."""
    active_device = device or get_device()
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "active_device": str(active_device),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "mps_fallback": mps_fallback_enabled(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 1),
    }

    if active_device.type == "cuda" and torch.cuda.is_available():
        idx = active_device.index if active_device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        info.update(
            {
                "cuda_version": torch.version.cuda,
                "gpu_name": props.name,
                "vram_total_gb": round(props.total_memory / (1024**3), 2),
            }
        )
    elif active_device.type == "mps":
        # Apple Silicon shares system memory with the GPU, so there is no separate VRAM figure
        info.update({"gpu_name": "Apple Silicon GPU (MPS)", "macos_version": platform.mac_ver()[0]})

    return info
