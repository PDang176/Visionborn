from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest
import torch

from src.utils import device as device_mod
from src.utils.device import (
    autocast,
    clear_memory,
    get_device,
    get_hardware_info,
    mps_fallback_enabled,
    supports_fp16,
    sync_device,
)

HAS_MPS_BACKEND = hasattr(torch.backends, "mps")
CUDA_REAL = torch.cuda.is_available()
MPS_REAL = HAS_MPS_BACKEND and torch.backends.mps.is_available()


def set_backends(monkeypatch, cuda: bool, mps: bool) -> None:
    """Pretend this machine has (or lacks) CUDA and Apple MPS."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    if HAS_MPS_BACKEND:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


class Recorder:
    """Stand-in for a torch backend function that records each call's arguments."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, *args) -> None:
        self.calls.append(args)


# ── get_device ───────────────────────────────────────────────────────────────


def test_get_device_explicit_cpu():
    dev = get_device("cpu")
    assert dev == torch.device("cpu")


def test_get_device_auto_priority_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_device("auto") == torch.device("cuda")
    assert get_device(None) == torch.device("cuda")


def test_get_device_auto_fallback_mps(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert get_device("auto") == torch.device("mps")


def test_get_device_auto_fallback_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert get_device("auto") == torch.device("cpu")


def test_get_device_raises_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        get_device("cuda")


def test_get_device_raises_when_mps_unavailable(monkeypatch):
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="MPS is not available"):
            get_device("mps")


def test_get_device_cuda_preferred_over_mps(monkeypatch):
    """A machine with both picks CUDA first."""
    set_backends(monkeypatch, cuda=True, mps=True)
    assert get_device("auto") == torch.device("cuda")


def test_get_device_explicit_request_is_case_insensitive(monkeypatch):
    set_backends(monkeypatch, cuda=True, mps=False)
    assert get_device("CPU") == torch.device("cpu")
    assert get_device("AUTO") == torch.device("cuda")


def test_get_device_explicit_cuda_index(monkeypatch):
    set_backends(monkeypatch, cuda=True, mps=False)
    assert get_device("cuda:0") == torch.device("cuda", 0)


def test_get_device_explicit_cuda_index_raises_when_unavailable(monkeypatch):
    set_backends(monkeypatch, cuda=False, mps=False)
    with pytest.raises(RuntimeError, match="cuda:1"):
        get_device("cuda:1")


def test_get_device_explicit_cpu_ignores_available_gpus(monkeypatch):
    """Forcing the CPU must work even on a machine with a GPU."""
    set_backends(monkeypatch, cuda=True, mps=True)
    assert get_device("cpu") == torch.device("cpu")


def test_get_device_matches_this_machine():
    """No mocks: auto resolves to the best backend this machine actually has."""
    expected = "cuda" if CUDA_REAL else "mps" if MPS_REAL else "cpu"
    assert get_device().type == expected


# ── MPS fallback ─────────────────────────────────────────────────────────────


def test_mps_fallback_set_by_package_import():
    """src/__init__.py enables the CPU fallback before torch loads (via tests/conftest.py)."""
    assert mps_fallback_enabled()


@pytest.mark.parametrize("value, expected", [("1", True), ("0", False), ("", False)])
def test_mps_fallback_reads_environment(monkeypatch, value, expected):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", value)
    assert mps_fallback_enabled() is expected


def test_mps_fallback_off_when_unset(monkeypatch):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    assert not mps_fallback_enabled()


@pytest.mark.skipif(not HAS_MPS_BACKEND, reason="torch build has no MPS backend")
def test_get_device_warns_on_mps_without_fallback(monkeypatch):
    set_backends(monkeypatch, cuda=False, mps=True)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    with pytest.warns(RuntimeWarning, match="PYTORCH_ENABLE_MPS_FALLBACK"):
        assert get_device("auto") == torch.device("mps")


@pytest.mark.skipif(not HAS_MPS_BACKEND, reason="torch build has no MPS backend")
def test_get_device_silent_on_mps_with_fallback(monkeypatch, recwarn):
    set_backends(monkeypatch, cuda=False, mps=True)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    assert get_device("auto") == torch.device("mps")
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


# ── FP16 / autocast ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("dev, expected", [("cuda", True), ("cuda:0", True), ("mps", False), ("cpu", False)])
def test_supports_fp16_only_on_cuda(dev, expected):
    assert supports_fp16(dev) is expected
    assert supports_fp16(torch.device(dev)) is expected


@pytest.mark.parametrize("dev", ["mps", "cpu"])
def test_autocast_is_noop_off_cuda(dev):
    assert isinstance(autocast(dev, use_fp16=True), contextlib.nullcontext)


def test_autocast_disabled_by_config():
    assert isinstance(autocast("cuda", use_fp16=False), contextlib.nullcontext)


def test_autocast_enabled_on_cuda():
    ctx = autocast("cuda", use_fp16=True)
    assert isinstance(ctx, torch.autocast)
    assert ctx.device == "cuda" and ctx.fast_dtype == torch.float16


def test_autocast_cpu_keeps_fp32():
    with autocast("cpu", use_fp16=True):
        out = torch.ones(2, 2) @ torch.ones(2, 2)
    assert out.dtype == torch.float32


# ── sync_device ──────────────────────────────────────────────────────────────


@pytest.fixture
def backend_calls(monkeypatch):
    """Replaces the CUDA/MPS synchronize & cache functions with recorders."""
    calls = SimpleNamespace(
        cuda_sync=Recorder(), mps_sync=Recorder(),
        cuda_empty=Recorder(), cuda_ipc=Recorder(), mps_empty=Recorder(), gc=Recorder(),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", calls.cuda_sync)
    monkeypatch.setattr(torch.cuda, "empty_cache", calls.cuda_empty)
    monkeypatch.setattr(torch.cuda, "ipc_collect", calls.cuda_ipc)
    monkeypatch.setattr(torch.mps, "synchronize", calls.mps_sync)
    monkeypatch.setattr(torch.mps, "empty_cache", calls.mps_empty)
    monkeypatch.setattr(device_mod.gc, "collect", calls.gc)
    return calls


def test_sync_device_cpu_is_noop(backend_calls):
    sync_device("cpu")
    sync_device(torch.device("cpu"))
    assert not backend_calls.cuda_sync.calls and not backend_calls.mps_sync.calls


def test_sync_device_cuda(backend_calls):
    sync_device("cuda")
    assert backend_calls.cuda_sync.calls == [(torch.device("cuda"),)]
    assert not backend_calls.mps_sync.calls


def test_sync_device_cuda_index(backend_calls):
    sync_device(torch.device("cuda", 0))
    assert backend_calls.cuda_sync.calls == [(torch.device("cuda", 0),)]


def test_sync_device_mps(backend_calls):
    sync_device("mps")
    assert backend_calls.mps_sync.calls == [()]
    assert not backend_calls.cuda_sync.calls


def test_sync_device_none_uses_cuda(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=True, mps=True)
    sync_device()
    assert len(backend_calls.cuda_sync.calls) == 1 and not backend_calls.mps_sync.calls


@pytest.mark.skipif(not HAS_MPS_BACKEND, reason="torch build has no MPS backend")
def test_sync_device_none_uses_mps(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=False, mps=True)
    sync_device()
    assert len(backend_calls.mps_sync.calls) == 1 and not backend_calls.cuda_sync.calls


def test_sync_device_none_on_cpu_only(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=False, mps=False)
    sync_device()
    assert not backend_calls.cuda_sync.calls and not backend_calls.mps_sync.calls


# ── clear_memory ─────────────────────────────────────────────────────────────


def test_clear_memory_cpu_only_collects_garbage(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=False, mps=False)
    clear_memory("cpu")
    assert len(backend_calls.gc.calls) == 1
    assert not (backend_calls.cuda_empty.calls or backend_calls.cuda_ipc.calls or backend_calls.mps_empty.calls)


def test_clear_memory_cuda(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=True, mps=False)
    clear_memory("cuda")
    assert len(backend_calls.gc.calls) == 1
    assert len(backend_calls.cuda_empty.calls) == 1 and len(backend_calls.cuda_ipc.calls) == 1
    assert not backend_calls.mps_empty.calls


def test_clear_memory_cuda_skipped_when_unavailable(monkeypatch, backend_calls):
    """A stale "cuda" device on a machine without CUDA must not touch the CUDA allocator."""
    set_backends(monkeypatch, cuda=False, mps=False)
    clear_memory("cuda")
    assert not backend_calls.cuda_empty.calls


def test_clear_memory_mps(backend_calls):
    clear_memory(torch.device("mps"))
    assert len(backend_calls.mps_empty.calls) == 1
    assert not backend_calls.cuda_empty.calls


def test_clear_memory_none_uses_cuda(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=True, mps=True)
    clear_memory()
    assert len(backend_calls.cuda_empty.calls) == 1 and not backend_calls.mps_empty.calls


@pytest.mark.skipif(not HAS_MPS_BACKEND, reason="torch build has no MPS backend")
def test_clear_memory_none_uses_mps(monkeypatch, backend_calls):
    """On a Mac (no CUDA), clear_memory() with no device must still free the MPS cache."""
    set_backends(monkeypatch, cuda=False, mps=True)
    clear_memory()
    assert len(backend_calls.mps_empty.calls) == 1 and not backend_calls.cuda_empty.calls


# ── get_hardware_info ────────────────────────────────────────────────────────

BASE_KEYS = {"os", "python_version", "torch_version", "active_device", "cuda_available",
             "mps_available", "mps_fallback", "cpu", "cpu_cores_physical", "cpu_cores_logical",
             "ram_total_gb"}


def test_hardware_info_cpu(monkeypatch):
    set_backends(monkeypatch, cuda=False, mps=False)
    info = get_hardware_info(torch.device("cpu"))
    assert set(info) == BASE_KEYS
    assert info["active_device"] == "cpu"
    assert info["cuda_available"] is False and info["mps_available"] is False
    assert info["torch_version"] == torch.__version__


def test_hardware_info_host_specs():
    """CPU cores and total RAM come from psutil, for every device."""
    info = get_hardware_info(torch.device("cpu"))
    assert info["cpu"]
    assert info["cpu_cores_logical"] >= (info["cpu_cores_physical"] or 1) >= 1
    assert info["ram_total_gb"] > 0


def test_hardware_info_defaults_to_get_device(monkeypatch):
    set_backends(monkeypatch, cuda=False, mps=False)
    assert get_hardware_info()["active_device"] == "cpu"


def test_hardware_info_cuda(monkeypatch):
    set_backends(monkeypatch, cuda=True, mps=False)
    requested = []

    def fake_props(idx):
        requested.append(idx)
        return SimpleNamespace(name="Fake GPU", total_memory=8 * 1024**3)

    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_props)
    info = get_hardware_info(torch.device("cuda", 1))
    assert requested == [1]
    assert info["active_device"] == "cuda:1"
    assert info["gpu_name"] == "Fake GPU"
    assert info["vram_total_gb"] == 8.0
    assert info["cuda_version"] == torch.version.cuda


def test_hardware_info_cuda_without_index_uses_device_0(monkeypatch):
    set_backends(monkeypatch, cuda=True, mps=False)
    requested = []
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda idx: requested.append(idx) or SimpleNamespace(name="g", total_memory=0))
    get_hardware_info(torch.device("cuda"))
    assert requested == [0]


@pytest.mark.skipif(not HAS_MPS_BACKEND, reason="torch build has no MPS backend")
def test_hardware_info_mps(monkeypatch):
    set_backends(monkeypatch, cuda=False, mps=True)
    info = get_hardware_info(torch.device("mps"))
    assert info["active_device"] == "mps"
    assert info["mps_available"] is True and info["mps_fallback"] is True
    assert "MPS" in info["gpu_name"]
    assert "vram_total_gb" not in info  # unified memory: no separate VRAM figure
    assert "macos_version" in info


def test_hardware_info_is_json_serializable():
    """It goes straight into benchmark logs."""
    json.dumps(get_hardware_info())


# ── Real hardware (skipped where the backend is absent) ──────────────────────


@pytest.mark.skipif(not CUDA_REAL, reason="no CUDA GPU on this machine")
def test_real_cuda_round_trip():
    dev = get_device("auto")
    assert dev.type == "cuda"
    with autocast(dev, use_fp16=True):
        out = torch.randn(64, 64, device=dev) @ torch.randn(64, 64, device=dev)
    assert out.device.type == "cuda" and out.dtype == torch.float16
    sync_device(dev)
    del out
    clear_memory(dev)
    info = get_hardware_info(dev)
    assert info["gpu_name"] == torch.cuda.get_device_name(0)
    assert info["vram_total_gb"] > 0


@pytest.mark.skipif(not MPS_REAL, reason="no Apple Silicon GPU on this machine")
def test_real_mps_round_trip():
    dev = get_device("auto")
    assert dev.type == "mps"
    with autocast(dev, use_fp16=True):  # no-op on MPS: stays FP32
        out = torch.randn(64, 64, device=dev) @ torch.randn(64, 64, device=dev)
    assert out.device.type == "mps" and out.dtype == torch.float32
    sync_device(dev)
    del out
    clear_memory(dev)
    assert get_hardware_info(dev)["active_device"] == "mps"


def test_real_cpu_round_trip():
    dev = get_device("cpu")
    out = torch.randn(8, 8, device=dev) @ torch.randn(8, 8, device=dev)
    sync_device(dev)
    clear_memory(dev)
    assert out.device.type == "cpu"
