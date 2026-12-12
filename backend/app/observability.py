"""Structured logging and in-process latency metrics (p50 / p95 per pipeline stage)."""

import json
import logging
import math
import sys
import threading
from collections import defaultdict, deque
from logging.handlers import RotatingFileHandler
from pathlib import Path


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO", log_file: str | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=2,
                                            encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = handlers
    root.setLevel(level.upper())


def log_event(logger: logging.Logger, msg: str, level: int = logging.INFO, **fields) -> None:
    logger.log(level, msg, extra={"fields": fields})


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. `values` need not be sorted."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


class LatencyMetrics:
    """Keeps the most recent `window` samples per metric name."""

    def __init__(self, window: int = 500) -> None:
        self._samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self._counters: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def observe(self, name: str, value_ms: float) -> None:
        with self._lock:
            self._samples[name].append(value_ms)

    def incr(self, name: str, by: int = 1) -> None:
        with self._lock:
            self._counters[name] += by

    def snapshot(self) -> dict:
        with self._lock:
            latencies = {
                name: {
                    "count": len(vals),
                    "p50_ms": round(percentile(list(vals), 50), 1),
                    "p95_ms": round(percentile(list(vals), 95), 1),
                    "max_ms": round(max(vals), 1) if vals else 0.0,
                }
                for name, vals in self._samples.items()
            }
            return {"latency": latencies, "counters": dict(self._counters)}
