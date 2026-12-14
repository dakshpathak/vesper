"""Latency metrics behind /metrics and the JSON log format."""

import json
import logging
import sys

import pytest

from app.observability import JsonFormatter, LatencyMetrics, percentile


@pytest.mark.parametrize(("values", "pct", "expected"), [
    ([], 50, 0.0),
    ([42.0], 95, 42.0),
    ([5, 1, 4, 2, 3], 50, 3),          # unsorted input
    ([1, 2, 3, 4], 50, 2),             # nearest rank, not interpolated
    (list(range(1, 101)), 95, 95),
    (list(range(1, 101)), 100, 100),
    ([10, 20, 30], 0, 10),             # rank never drops below 1
])
def test_percentile_nearest_rank(values, pct, expected):
    assert percentile(values, pct) == expected


def test_snapshot_reports_p50_p95_max_and_counters():
    metrics = LatencyMetrics()
    for ms in range(1, 101):
        metrics.observe("first_audio_ms", float(ms))
    metrics.incr("barge_ins")
    metrics.incr("barge_ins", by=2)

    snap = metrics.snapshot()
    assert snap["latency"]["first_audio_ms"] == {
        "count": 100, "p50_ms": 50.0, "p95_ms": 95.0, "max_ms": 100.0,
    }
    assert snap["counters"] == {"barge_ins": 3}


def test_window_keeps_only_recent_samples():
    metrics = LatencyMetrics(window=3)
    for ms in (1000.0, 10.0, 20.0, 30.0):   # the slow first sample falls out
        metrics.observe("stt_ms", ms)
    stats = metrics.snapshot()["latency"]["stt_ms"]
    assert stats["count"] == 3
    assert stats["max_ms"] == 30.0


def test_empty_snapshot():
    assert LatencyMetrics().snapshot() == {"latency": {}, "counters": {}}


def test_json_formatter_merges_fields_and_exceptions():
    formatter = JsonFormatter()
    record = logging.LogRecord("vesper.call", logging.INFO, __file__, 1, "turn done %s", ("ok",),
                               None)
    record.fields = {"call_id": "abc", "first_audio_ms": 412.5}
    payload = json.loads(formatter.format(record))
    assert payload["msg"] == "turn done ok"
    assert payload["level"] == "INFO" and payload["logger"] == "vesper.call"
    assert payload["call_id"] == "abc" and payload["first_audio_ms"] == 412.5

    try:
        raise ValueError("boom")
    except ValueError:
        err = logging.LogRecord("vesper", logging.ERROR, __file__, 1, "failed", (), sys.exc_info())
    payload = json.loads(formatter.format(err))
    assert "ValueError: boom" in payload["exc"]
