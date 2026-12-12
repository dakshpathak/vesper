"""Staff desk: where handed-off calls wait for a person.

When the agent hands off (on request, for medical questions, or because every model is
down), the call joins this queue instead of hearing a promise nobody keeps. Staff see it
on the dashboard, join the call, talk to the caller (their text is spoken to the caller),
and can hand the call back to the agent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.pipeline.session import CallSession


class StaffDesk:
    def __init__(self) -> None:
        self._sessions: dict[str, CallSession] = {}

    def register(self, session: CallSession) -> None:
        self._sessions[session.id] = session

    def unregister(self, session: CallSession) -> None:
        self._sessions.pop(session.id, None)

    def get(self, session_id: str) -> CallSession | None:
        return self._sessions.get(session_id)

    def queue(self) -> list[dict[str, Any]]:
        waiting = [s for s in self._sessions.values() if s.staff_state is not None]
        waiting.sort(key=lambda s: s.handoff_at or 0)
        return [
            {
                "session_id": s.id,
                "state": s.staff_state,
                "reason": s.handoff_reason,
                "since": s.handoff_at,
                "transcript": s.transcript[-40:],
            }
            for s in waiting
        ]
