"""Dashboard pub/sub (EventBus, LiveCalls) and the staff hand-off queue (StaffDesk)."""

from types import SimpleNamespace

import pytest

from app.events import EventBus, LiveCalls
from app.staff import StaffDesk


async def test_publish_reaches_every_subscriber_with_a_timestamp():
    bus = EventBus()
    async with bus.subscribe() as a, bus.subscribe() as b:
        assert bus.subscriber_count == 2
        bus.publish({"type": "booking", "id": 7})
        for queue in (a, b):
            event = queue.get_nowait()
            assert event["type"] == "booking" and event["id"] == 7
            assert isinstance(event["ts"], float)


async def test_publish_keeps_a_timestamp_the_publisher_set():
    bus = EventBus()
    async with bus.subscribe() as queue:
        bus.publish({"type": "x", "ts": 123.0})
        assert queue.get_nowait()["ts"] == 123.0


async def test_slow_subscriber_drops_events_without_starving_the_others():
    bus = EventBus(queue_size=2)
    async with bus.subscribe() as slow, bus.subscribe() as fast:
        for i in range(2):
            bus.publish({"n": i})
        fast.get_nowait(), fast.get_nowait()   # fast keeps up, slow never reads

        bus.publish({"n": 2})                   # must not raise or block

        assert bus.dropped == 1
        assert fast.get_nowait()["n"] == 2
        assert [slow.get_nowait()["n"] for _ in range(2)] == [0, 1]


async def test_publish_with_no_subscribers_is_a_no_op():
    bus = EventBus()
    bus.publish({"type": "x"})
    assert bus.dropped == 0


async def test_subscription_is_removed_even_when_the_consumer_crashes():
    bus = EventBus()
    with pytest.raises(RuntimeError):
        async with bus.subscribe():
            assert bus.subscriber_count == 1
            raise RuntimeError("dashboard socket closed")
    assert bus.subscriber_count == 0
    bus.publish({"type": "x"})                  # nobody left to deliver to
    assert bus.dropped == 0


def test_live_calls_track_turns_and_truncate_the_last_line():
    calls = LiveCalls()
    calls.start("s1")
    calls.update("s1", "hello")
    calls.update("s1", "x" * 500)
    (call,) = calls.snapshot()
    assert call["session_id"] == "s1"
    assert call["turns"] == 2
    assert len(call["last"]) == 140


def test_live_calls_ignore_updates_for_unknown_or_ended_calls():
    calls = LiveCalls()
    calls.update("ghost", "hi")                 # never started
    calls.start("s1")
    calls.end("s1")
    calls.update("s1", "late transcript")       # arrives after hang-up
    calls.end("s1")                             # double end is harmless
    assert calls.snapshot() == []


def _session(sid, staff_state=None, handoff_at=None, transcript=()):
    return SimpleNamespace(id=sid, staff_state=staff_state, handoff_at=handoff_at,
                           handoff_reason="caller asked" if staff_state else None,
                           transcript=list(transcript))


def test_staff_queue_lists_only_handed_off_calls_oldest_first():
    desk = StaffDesk()
    desk.register(_session("talking-to-agent"))
    desk.register(_session("newer", "waiting", handoff_at=200.0))
    desk.register(_session("older", "joined", handoff_at=100.0))

    queue = desk.queue()

    assert [q["session_id"] for q in queue] == ["older", "newer"]
    assert queue[0] == {"session_id": "older", "state": "joined",
                        "reason": "caller asked", "since": 100.0, "transcript": []}


def test_staff_queue_sends_only_the_recent_transcript():
    desk = StaffDesk()
    lines = [{"role": "caller", "text": str(i)} for i in range(100)]
    desk.register(_session("s1", "waiting", handoff_at=1.0, transcript=lines))
    (entry,) = desk.queue()
    assert entry["transcript"] == lines[-40:]


def test_staff_desk_unregister_removes_the_call_and_tolerates_repeats():
    desk = StaffDesk()
    session = _session("s1", "waiting", handoff_at=1.0)
    desk.register(session)
    assert desk.get("s1") is session

    desk.unregister(session)
    desk.unregister(session)

    assert desk.get("s1") is None
    assert desk.queue() == []
