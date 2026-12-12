"""WebSocket call protocol.

Client -> server
  binary frame                     part of the current utterance (an encoded audio file,
                                   e.g. WAV or WebM; may be split across frames)
  {"type": "end_of_utterance",
   "filename": "utt.webm"}         transcribe the buffered audio and respond
  {"type": "text", "text": "..."}  typed input (debugging, evals, accessibility)
  {"type": "interrupt"}            caller started talking: stop the agent now

Server -> client
  {"type": "ready", "session_id"}            call is live
  {"type": "state", "state"}                 idle | transcribing | thinking
  {"type": "turn_start", "turn"}             a new agent reply begins
  {"type": "transcript", "text"}             what the caller said ("" + "dropped" if noise)
  {"type": "agent_delta", "text"}            streamed tokens, for live captions
  {"type": "agent_text", "text"}             one sentence of the agent's reply, ready to speak
  {"type": "audio", "format", "sample_rate", "bytes"} then one binary frame of audio
  {"type": "tool", "name", "result"}         a tool the agent ran
  {"type": "interrupted", "reason"}          the agent stopped speaking
  {"type": "handoff", "reason"}              transfer to staff
  {"type": "turn_metrics", ...}              latency for the turn just finished
  {"type": "error", "code", "message"}
"""

import asyncio
import contextlib
import json
import logging
import secrets
from datetime import date

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.container import Container
from app.observability import log_event
from app.pipeline.session import CallSession, UtteranceTooLarge

logger = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws/call")
async def call(ws: WebSocket) -> None:
    await ws.accept()
    container: Container = ws.app.state.container
    send_lock = asyncio.Lock()
    closed = False

    async def send_json(payload: dict) -> None:
        nonlocal closed
        if closed:
            return
        async with send_lock:
            try:
                await ws.send_text(json.dumps(payload, ensure_ascii=False))
            except (WebSocketDisconnect, RuntimeError):
                closed = True  # caller hung up mid-reply; finish quietly

    async def send_bytes(data: bytes) -> None:
        nonlocal closed
        if closed:
            return
        async with send_lock:
            try:
                await ws.send_bytes(data)
            except (WebSocketDisconnect, RuntimeError):
                closed = True

    settings = container.settings
    session = CallSession(
        container.agent, container.stt, container.tts, container.metrics, send_json, send_bytes,
        clinic_name=settings.clinic_name, agent_name=settings.agent_name,
        max_utterance_bytes=settings.max_utterance_bytes,
        min_utterance_bytes=settings.min_utterance_bytes,
        bus=container.bus, live_calls=container.live_calls,
    )
    container.metrics.incr("calls")
    container.desk.register(session)
    log_event(logger, "call_started", session=session.id)
    await session.start()

    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                try:
                    await session.on_audio(message["bytes"])
                except UtteranceTooLarge as exc:
                    await send_json({"type": "error", "code": "too_large", "message": str(exc)})
                continue
            try:
                event = json.loads(message.get("text") or "")
            except json.JSONDecodeError:
                await send_json({"type": "error", "code": "bad_json", "message": "invalid JSON"})
                continue
            kind = event.get("type") if isinstance(event, dict) else None
            if kind == "text":
                await session.on_text(str(event.get("text", "")))
            elif kind == "end_of_utterance":
                await session.on_end_of_utterance(str(event.get("filename") or "utterance.wav"))
            elif kind == "interrupt":
                await session.interrupt()
            elif kind == "ping":
                await send_json({"type": "pong"})
            else:
                await send_json({"type": "error", "code": "unknown_event",
                                 "message": f"unknown event type: {kind!r}"})
    except WebSocketDisconnect:
        pass
    finally:
        closed = True
        await session.close()
        container.desk.unregister(session)
        log_event(logger, "call_ended", session=session.id, turns=len(session.history))


def dashboard_snapshot(container: Container, day: date | None = None) -> dict:
    now = container.now()
    day = day or now.date()
    return {
        "type": "snapshot",
        "date": day.isoformat(),
        "now": now.isoformat(timespec="minutes"),
        "clinic_name": container.settings.clinic_name,
        "schedule": container.repo.schedule(day, now),
        "bookings": [b.as_dict() for b in container.repo.list_bookings()][-50:],
        "live_calls": container.live_calls.snapshot(),
        "staff_queue": container.desk.queue(),
        "metrics": container.metrics.snapshot(),
        "providers": [
            {"name": p.name, "available": container.llm.breakers[p.name].available()}
            for p in container.llm.providers
        ],
    }


@router.websocket("/ws/dashboard")
async def dashboard(ws: WebSocket) -> None:
    """Live feed for the staff dashboard: a snapshot, then every event as it happens."""
    container: Container = ws.app.state.container
    expected = container.settings.admin_api_key
    given = ws.query_params.get("key")
    if expected and not (given and secrets.compare_digest(given, expected)):
        await ws.close(code=4401)
        return
    await ws.accept()
    lock = asyncio.Lock()

    async def send(payload: dict) -> None:
        async with lock:
            await ws.send_text(json.dumps(payload, ensure_ascii=False))

    async def pump(queue: asyncio.Queue) -> None:
        await send(dashboard_snapshot(container))
        while True:
            event = await queue.get()
            await send(event)
            if event["type"] in SNAPSHOT_TRIGGERS:
                # Cheap to rebuild; keeps the grid, queue and metrics exactly right.
                await send(dashboard_snapshot(container))

    async def commands() -> None:
        while True:
            try:
                cmd = json.loads(await ws.receive_text())
            except json.JSONDecodeError:
                continue
            await handle_staff_command(container, cmd, send)

    async with container.bus.subscribe() as queue:
        tasks = [asyncio.create_task(pump(queue)), asyncio.create_task(commands())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                    await task


SNAPSHOT_TRIGGERS = {"booking_created", "booking_cancelled", "turn_metrics", "call_started",
                     "call_ended", "staff_update"}


async def handle_staff_command(container: Container, cmd: dict, send) -> None:
    """Commands from the staff dashboard: join, say, release a handed-off call."""
    kind = cmd.get("type")
    session = container.desk.get(str(cmd.get("session_id", "")))
    if kind not in {"staff_join", "staff_say", "staff_release"}:
        await send({"type": "staff_error", "message": f"unknown command {kind!r}"})
        return
    if session is None:
        await send({"type": "staff_error", "message": "That call has ended."})
        return
    if kind == "staff_join":
        ok = await session.staff_join()
    elif kind == "staff_say":
        ok = await session.staff_say(str(cmd.get("text", "")))
    else:
        ok = await session.staff_release()
    if not ok:
        await send({"type": "staff_error",
                    "message": "That action isn't possible for this call now."})
