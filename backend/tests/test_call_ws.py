"""End-to-end over the real WebSocket endpoint, with fake models."""

import json

from fastapi.testclient import TestClient

from app.config import Settings
from app.container import Container
from app.llm import LLMRouter
from app.main import create_app
from app.observability import LatencyMetrics
from tests.conftest import make_agent, now
from tests.fakes import FailingLLM, FakeSTT, FakeTTS, ScriptedLLM, call_tool, say


def build(tools, repo, llm_providers, stt=None, tts=None, admin_key=None, min_bytes=0):
    settings = Settings(_env_file=None, admin_api_key=admin_key, clinic_name="Test Clinic",
                        min_utterance_bytes=min_bytes)
    metrics = LatencyMetrics()
    router = LLMRouter(llm_providers, metrics)
    container = Container(settings, metrics, repo, make_agent(router, tools),
                          stt or FakeSTT(), tts or FakeTTS(), router, now)
    return TestClient(create_app(container=container))


def receive_until(ws, kind, limit=50):
    seen = []
    for _ in range(limit):
        msg = ws.receive()
        if msg.get("bytes") is not None:
            seen.append({"type": "_binary", "data": msg["bytes"]})
            continue
        event = json.loads(msg["text"])
        seen.append(event)
        if event["type"] == kind:
            return seen
    raise AssertionError(f"never received {kind}: {seen}")


def test_voice_turn_end_to_end(tools, repo):
    stt = FakeSTT("Is Dr. Mehta free tomorrow?")
    llm = ScriptedLLM([
        call_tool("check_availability", doctor_id="dr-mehta", date="2026-12-15"),
        say("Yes, Dr. Mehta has slots from 10 AM tomorrow. ", "What time suits you?"),
    ], name="groq")
    with build(tools, repo, [llm], stt=stt) as client, client.websocket_connect("/ws/call") as ws:
        events = receive_until(ws, "audio")  # greeting
        assert events[0]["type"] == "ready"
        ws.receive_bytes()

        ws.send_bytes(b"RIFF....fake-wav-part1")
        ws.send_bytes(b"part2")
        ws.send_text(json.dumps({"type": "end_of_utterance"}))
        events = receive_until(ws, "turn_metrics")

    assert stt.received == [b"RIFF....fake-wav-part1part2"]
    kinds = [e["type"] for e in events if e["type"] != "state"]
    assert kinds[0] == "transcript"
    assert "tool" in kinds
    assert [e["text"] for e in events if e["type"] == "agent_text"] == [
        "Yes, Dr. Mehta has slots from 10 AM tomorrow.", "What time suits you?"]
    assert sum(1 for e in events if e["type"] == "_binary") == 2
    metrics = events[-1]
    assert metrics["provider"] == "groq"
    assert metrics["stt_ms"] is not None and metrics["first_audio_ms"] is not None


def test_barge_in_keeps_only_what_was_heard(tools, repo):
    # Slow TTS so the turn is still speaking when the caller interrupts.
    llm = ScriptedLLM([say("This is the first sentence. ", "This second sentence is never heard. ")])
    tts = FakeTTS()
    client = build(tools, repo, [llm], tts=tts)
    with client, client.websocket_connect("/ws/call") as ws:
        receive_until(ws, "audio")
        ws.receive_bytes()
        tts.delay_s = 0.3
        ws.send_text(json.dumps({"type": "text", "text": "hello"}))
        receive_until(ws, "agent_text")
        ws.send_text(json.dumps({"type": "interrupt"}))
        events = receive_until(ws, "interrupted")
        assert events[-1]["reason"] == "client"

    container = client.app.state.container
    assert container.metrics.snapshot()["counters"]["barge_ins"] == 1


def test_llm_outage_apologises_and_hands_off(tools, repo):
    with build(tools, repo, [FailingLLM("groq"), FailingLLM("ollama")]) as client, \
            client.websocket_connect("/ws/call") as ws:
        receive_until(ws, "audio")
        ws.receive_bytes()
        ws.send_text(json.dumps({"type": "text", "text": "I need an appointment"}))
        events = receive_until(ws, "turn_metrics")
    assert any(e["type"] == "handoff" and e["reason"] == "llm_unavailable" for e in events)
    assert any("having a problem" in e.get("text", "") for e in events if e["type"] == "agent_text")


def test_bad_messages_get_errors_not_disconnects(tools, repo):
    with build(tools, repo, [ScriptedLLM([])]) as client, client.websocket_connect("/ws/call") as ws:
        receive_until(ws, "audio")
        ws.receive_bytes()
        ws.send_text("{not json")
        assert receive_until(ws, "error")[-1]["code"] == "bad_json"
        ws.send_text(json.dumps({"type": "dance"}))
        assert receive_until(ws, "error")[-1]["code"] == "unknown_event"


def test_admin_endpoints_need_key(tools, repo):
    with build(tools, repo, [ScriptedLLM([])], admin_key="s3cret") as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/metrics").status_code == 401
        assert client.get("/api/bookings", headers={"X-Admin-Key": "s3cret"}).status_code == 200
        assert len(client.get("/api/doctors").json()["doctors"]) == 3


def drain_greeting(ws):
    receive_until(ws, "audio")
    ws.receive_bytes()
    receive_until(ws, "state")


def test_short_clips_and_whisper_hallucinations_are_dropped(tools, repo):
    stt = FakeSTT("Thanks for watching!")
    llm = ScriptedLLM([])
    with build(tools, repo, [llm], stt=stt, min_bytes=100) as client, \
            client.websocket_connect("/ws/call") as ws:
        drain_greeting(ws)
        ws.send_bytes(b"x" * 10)
        ws.send_text(json.dumps({"type": "end_of_utterance"}))
        assert receive_until(ws, "transcript")[-1]["dropped"] == "too_short"
        assert stt.received == []

        ws.send_bytes(b"x" * 500)
        ws.send_text(json.dumps({"type": "end_of_utterance"}))
        assert receive_until(ws, "transcript")[-1]["dropped"] == "noise"
        assert receive_until(ws, "state")[-1]["state"] == "idle"
    assert llm.requests == []  # the agent never answered noise


def test_streams_deltas_and_states(tools, repo):
    llm = ScriptedLLM([say("Sure, ", "go ", "ahead. ")])
    with build(tools, repo, [llm]) as client, client.websocket_connect("/ws/call") as ws:
        drain_greeting(ws)
        ws.send_text(json.dumps({"type": "text", "text": "hello"}))
        events = receive_until(ws, "turn_metrics")
    states = [e["state"] for e in events if e["type"] == "state"]
    assert states[0] == "thinking"
    assert "".join(e["text"] for e in events if e["type"] == "agent_delta") == "Sure, go ahead. "


def test_markdown_is_never_spoken(tools, repo):
    llm = ScriptedLLM([say("**Dr. Mehta** is free tomorrow.")])
    with build(tools, repo, [llm]) as client, client.websocket_connect("/ws/call") as ws:
        drain_greeting(ws)
        ws.send_text(json.dumps({"type": "text", "text": "tomorrow?"}))
        events = receive_until(ws, "turn_metrics")
    assert [e["text"] for e in events if e["type"] == "agent_text"] == ["Dr. Mehta is free tomorrow."]


def test_dashboard_gets_live_booking(tools, repo):
    llm = ScriptedLLM([
        call_tool("book_appointment", doctor_id="dr-iyer", date="2026-12-14", time="15:00",
                  patient_name="Meera Shah", phone="9876543210"),
        say("You are booked."),
    ])
    client = build(tools, repo, [llm])
    with client:
        container = client.app.state.container
        tools.publish = container.bus.publish  # wire the fixture's tools to this app's bus
        with client.websocket_connect("/ws/dashboard") as dash:
            snap = json.loads(dash.receive_text())
            assert snap["type"] == "snapshot" and len(snap["schedule"]) == 3
            with client.websocket_connect("/ws/call") as ws:
                drain_greeting(ws)
                ws.send_text(json.dumps({"type": "text", "text": "please book it"}))
                receive_until(ws, "turn_metrics")
            seen = []
            for _ in range(40):
                event = json.loads(dash.receive_text())
                seen.append(event)
                if event["type"] == "booking_created":
                    break
            assert seen[-1]["booking"]["patient_name"] == "Meera Shah"
            snap = json.loads(dash.receive_text())
            iyer = next(d for d in snap["schedule"] if d["doctor"]["id"] == "dr-iyer")
            cell = next(s for s in iyer["slots"] if s["time"] == "15:00")
            assert cell["status"] == "booked"


def test_dashboard_requires_key_when_set(tools, repo):
    import pytest
    from starlette.websockets import WebSocketDisconnect

    with build(tools, repo, [ScriptedLLM([])], admin_key="k") as client:
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/dashboard") as ws:
            ws.receive_text()
        with client.websocket_connect("/ws/dashboard?key=k") as ws:
            assert json.loads(ws.receive_text())["type"] == "snapshot"
        assert client.get("/api/schedule", headers={"X-Admin-Key": "k"}).status_code == 200


def test_diagnostics_reports_each_provider(tools, repo):
    good = ScriptedLLM([say("ok"), call_tool("list_doctors")], name="groq")
    no_tools = ScriptedLLM([say("ok"), say("Dr. Mehta and Dr. Iyer.")], name="openrouter")
    down = FailingLLM("ollama", __import__("app.llm", fromlist=["ProviderError"]).ProviderError(
        "ollama", "transport error: ConnectError('connection refused')"))
    with build(tools, repo, [good, no_tools, down]) as client:
        d = client.get("/api/diagnostics").json()
    assert d["ok"] is True and "groq" in d["summary"]
    by_name = {p["name"]: p for p in d["providers"]}
    assert by_name["groq"]["ok"] is True
    assert by_name["openrouter"]["tools"]["ok"] is False
    assert "Ollama isn't running" in by_name["ollama"]["chat"]["detail"]
    assert d["speech_to_text"]["ok"] is False  # no key in tests


def test_diagnostics_when_nothing_works(tools, repo):
    from app.llm import RateLimited

    with build(tools, repo, [FailingLLM("groq", RateLimited("groq", 30))]) as client:
        d = client.get("/api/diagnostics").json()
    assert d["ok"] is False
    assert "Rate limited" in d["providers"][0]["chat"]["detail"]


def test_staff_takeover_end_to_end(tools, repo):
    """Handoff -> call waits in the staff queue -> staff joins and talks -> hands back."""
    llm = ScriptedLLM([
        call_tool("handoff_to_human", reason="caller wants to talk to a person"),
        say("Of course, a staff member will join the call shortly."),
        say("Go ahead, please."),
    ])
    client = build(tools, repo, [llm])
    with client, client.websocket_connect("/ws/dashboard") as dash, \
            client.websocket_connect("/ws/call") as ws:
        drain_greeting(ws)
        ws.send_text(json.dumps({"type": "text", "text": "let me talk to a real person"}))
        events = receive_until(ws, "turn_metrics")
        assert any(e["type"] == "handoff" for e in events)

        def snapshot_with_queue():
            for _ in range(60):
                e = json.loads(dash.receive_text())
                if e["type"] == "snapshot" and e["staff_queue"]:
                    return e
            raise AssertionError("queue never showed up")

        queued = snapshot_with_queue()["staff_queue"][0]
        assert queued["state"] == "waiting" and "person" in queued["reason"]
        sid = queued["session_id"]

        # While waiting, the agent must not answer the caller.
        before = len(llm.requests)
        ws.send_text(json.dumps({"type": "text", "text": "hello? is anyone there?"}))
        receive_until(ws, "state")
        assert len(llm.requests) == before

        dash.send_text(json.dumps({"type": "staff_join", "session_id": sid}))
        receive_until(ws, "staff_joined")
        dash.send_text(json.dumps({"type": "staff_say", "session_id": sid,
                                   "text": "Hello, this is Priya from reception."}))
        assert "Priya" in receive_until(ws, "staff_text")[-1]["text"]

        dash.send_text(json.dumps({"type": "staff_release", "session_id": sid}))
        receive_until(ws, "staff_left")
        back = receive_until(ws, "agent_text")[-1]["text"]
        assert "again" in back

        # The agent answers again after hand-back, and it saw the staff conversation.
        ws.send_text(json.dumps({"type": "text", "text": "okay, thanks"}))
        receive_until(ws, "turn_metrics")
        last_request = " ".join(str(m.get("content")) for m in llm.requests[-1])
        assert "Priya" in last_request


def test_staff_command_for_unknown_call(tools, repo):
    with build(tools, repo, [ScriptedLLM([])]) as client, \
            client.websocket_connect("/ws/dashboard") as dash:
        json.loads(dash.receive_text())
        dash.send_text(json.dumps({"type": "staff_join", "session_id": "nope"}))
        assert json.loads(dash.receive_text())["type"] == "staff_error"


def test_stage_directions_are_never_spoken(tools, repo):
    llm = ScriptedLLM([say("Would you like an appointment with Dr. Kavya Iyer (pediatrician)? ",
                           "(Waiting for user response)")])
    with build(tools, repo, [llm]) as client, client.websocket_connect("/ws/call") as ws:
        drain_greeting(ws)
        ws.send_text(json.dumps({"type": "text", "text": "kavya iyer"}))
        events = receive_until(ws, "turn_metrics")
    spoken = [e["text"] for e in events if e["type"] == "agent_text"]
    assert spoken == ["Would you like an appointment with Dr. Kavya Iyer (pediatrician)?"]
