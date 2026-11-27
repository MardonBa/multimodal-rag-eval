"""QuotaGate: pause at >= threshold until resets_at_ms (fake clock)."""

from __future__ import annotations

import threading

from mmrag.enrich import QuotaGate


class FakeClock:
    def __init__(self, now_ms: float = 1_000_000.0) -> None:
        self.now_ms = now_ms
        self.sleeps: list[float] = []
        self._lock = threading.Lock()

    def __call__(self) -> float:
        return self.now_ms

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.sleeps.append(seconds)
            self.now_ms += seconds * 1000.0


def meter(used: float, resets_at_ms: float | None) -> dict[str, float | None]:
    return {"used_percent": used, "resets_at_ms": resets_at_ms}


def gate(clock: FakeClock, **kw: float) -> QuotaGate:
    return QuotaGate(clock=clock, sleep=clock.sleep, **kw)


def test_below_threshold_never_pauses() -> None:
    clock = FakeClock()
    g = gate(clock)
    g.observe({"window": meter(89.9, clock.now_ms + 5000), "weekly": meter(10, None)})
    g.wait()
    assert clock.sleeps == [] and g.pauses == 0


def test_pauses_until_resets_at_then_resumes() -> None:
    clock = FakeClock()
    g = gate(clock)
    g.observe({"window": meter(90, clock.now_ms + 120_000), "weekly": meter(4, clock.now_ms + 1)})
    g.wait()
    assert clock.now_ms == 1_000_000.0 + 120_000  # slept exactly until the reset
    assert sum(clock.sleeps) == 120.0
    assert g.pauses == 1 and g.paused_s == 120.0
    g.wait()  # resumed: no further sleeping
    assert sum(clock.sleeps) == 120.0


def test_weekly_meter_also_pauses_and_latest_reset_wins() -> None:
    clock = FakeClock()
    g = gate(clock)
    g.observe(
        {"window": meter(95, clock.now_ms + 10_000), "weekly": meter(97, clock.now_ms + 50_000)}
    )
    g.wait()
    assert sum(clock.sleeps) == 50.0


def test_sleeps_in_bounded_steps() -> None:
    clock = FakeClock()
    g = gate(clock, max_sleep_s=30.0)
    g.observe({"window": meter(99, clock.now_ms + 100_000)})
    g.wait()
    assert clock.sleeps == [30.0, 30.0, 30.0, 10.0]


def test_configurable_threshold() -> None:
    clock = FakeClock()
    g = gate(clock, pause_threshold=50.0)
    g.observe({"window": meter(50, clock.now_ms + 1000)})
    g.wait()
    assert sum(clock.sleeps) == 1.0


def test_stale_reset_in_the_past_does_not_pause() -> None:
    clock = FakeClock()
    g = gate(clock)
    g.observe({"window": meter(100, clock.now_ms - 1)})
    g.wait()
    assert clock.sleeps == [] and g.pauses == 0


def test_missing_reset_time_uses_fallback_pause() -> None:
    clock = FakeClock()
    g = gate(clock)
    g.observe({"weekly": meter(92, None)})
    g.wait()
    assert sum(clock.sleeps) == 300.0


def test_observe_none_or_empty_is_ignored() -> None:
    g = gate(FakeClock())
    g.observe(None)
    g.observe({})
    g.wait()
    assert g.last_allowance is None
