"""Stage-wise latency profiler (milliseconds) for the benchmark harness.

    timer = StageTimer(devices=[identifier.device])
    with timer.stage("detect"):
        cards = detector.detect_and_rectify(frame)
    with timer.stage("identify") as t:
        result = identifier.identify(cards[0].rectified_crop)
    print(t.ms, timer.summary())

GPU work is queued, not finished, when a PyTorch call returns. Each stage therefore calls
sync_device() for every device it was given just before starting and just before stopping its
clock, so the time covers the GPU work too. Give no devices for CPU-only stages: they need no
sync, and syncing an idle GPU would only add noise.
"""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/utils/timer.py is a library module and can't be run on its own. "
                     "Import it (from src.utils.timer import ...) or run a script in scripts/.")

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional

import numpy as np

from src.utils.device import sync_device


@dataclass
class StageTime:
    """One timed span. `ms` is filled in when its `with` block exits."""

    name: str
    ms: float = float("nan")


def latency_stats(samples_ms: Iterable[float]) -> Dict[str, float]:
    """count, mean, median, p95, min, max and fps (1000 / median) of a list of times in ms."""
    values = np.asarray([v for v in samples_ms if v == v], dtype=np.float64)  # drop NaN
    if values.size == 0:
        return {"count": 0, "mean_ms": float("nan"), "median_ms": float("nan"),
                "p95_ms": float("nan"), "min_ms": float("nan"), "max_ms": float("nan"),
                "fps": float("nan")}
    median = float(np.median(values))
    return {
        "count": int(values.size),
        "mean_ms": float(values.mean()),
        "median_ms": median,
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "fps": 1000.0 / median if median > 0 else float("inf"),
    }


class StageTimer:
    """Times named stages and keeps every sample, so medians and p95s can be reported.

    Args:
        devices: PyTorch devices (or "cuda" / "mps" strings) whose queued work belongs to the
            timed stages. Duplicates and CPU devices are dropped. None or empty: no sync.
        enabled: False turns stage() into a no-op that records nothing (for warm-up passes).
    """

    def __init__(self, devices: Optional[Iterable] = None, enabled: bool = True) -> None:
        self.devices = self._gpu_devices(devices or [])
        self.enabled = enabled
        self.samples: Dict[str, List[float]] = {}

    @staticmethod
    def _gpu_devices(devices: Iterable) -> list:
        seen, out = set(), []
        for dev in devices:
            if dev is None:
                continue
            key = str(dev)
            if key.startswith("cpu") or key in seen:
                continue
            seen.add(key)
            out.append(dev)
        return out

    def sync(self) -> None:
        """Wait for every GPU this timer covers to finish its queued work."""
        for dev in self.devices:
            sync_device(dev)

    @contextmanager
    def stage(self, name: str) -> Iterator[StageTime]:
        """Time the `with` block as one sample of `name`. Yields a StageTime whose `ms` is set on exit."""
        span = StageTime(name)
        if not self.enabled:
            yield span
            return
        self.sync()
        start = time.perf_counter_ns()
        try:
            yield span
        finally:
            self.sync()
            span.ms = (time.perf_counter_ns() - start) / 1e6
            self.samples.setdefault(name, []).append(span.ms)

    def last(self, name: str) -> float:
        """The most recent sample of `name` in ms (NaN if it was never timed)."""
        values = self.samples.get(name)
        return values[-1] if values else float("nan")

    def summary(self) -> Dict[str, Dict[str, float]]:
        """latency_stats() for every stage timed so far."""
        return {name: latency_stats(values) for name, values in self.samples.items()}

    def reset(self) -> None:
        self.samples.clear()
