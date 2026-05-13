"""Performance timer — measures per-stage latency of the game loop."""

from dataclasses import dataclass
import time


@dataclass
class PerfMetrics:
    capture_ms: float = 0.0
    detect_ms: float = 0.0
    decide_ms: float = 0.0
    execute_ms: float = 0.0
    draw_ms: float = 0.0
    total_ms: float = 0.0

    def summary(self) -> str:
        return (
            f"CAP:{self.capture_ms:.0f}ms DET:{self.detect_ms:.0f}ms "
            f"BRAIN:{self.decide_ms:.0f}ms EXEC:{self.execute_ms:.0f}ms "
            f"DRAW:{self.draw_ms:.0f}ms TOT:{self.total_ms:.0f}ms"
        )


class PerfTimer:
    """Context-style timer for pipeline stages."""

    def __init__(self):
        self.metrics = PerfMetrics()
        self._starts: dict[str, float] = {}
        self._total_start = 0.0

    def start_total(self) -> None:
        self._total_start = time.perf_counter()

    def start(self, stage: str) -> None:
        self._starts[stage] = time.perf_counter()

    def end(self, stage: str) -> None:
        elapsed = (time.perf_counter() - self._starts[stage]) * 1000
        if stage == "capture":
            self.metrics.capture_ms = elapsed
        elif stage == "detect":
            self.metrics.detect_ms = elapsed
        elif stage == "decide":
            self.metrics.decide_ms = elapsed
        elif stage == "execute":
            self.metrics.execute_ms = elapsed
        elif stage == "draw":
            self.metrics.draw_ms = elapsed

    def end_total(self) -> None:
        self.metrics.total_ms = (time.perf_counter() - self._total_start) * 1000
