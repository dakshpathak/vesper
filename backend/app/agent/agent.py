"""The conversation loop: stream the model's reply, run any tools it asks for, repeat.

History contract: `respond` appends the user turn and every tool round to `history`.
The caller appends the assistant's final spoken text, because only the caller knows how
much of it was actually played before the user interrupted (barge-in).
"""

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from app.agent.prompts import render_system_prompt
from app.agent.tools import HANDOFF_TOOL, ClinicTools
from app.llm.base import ProviderUsed, StreamEvent, TextDelta, ToolCallsReady


class StreamingLLM(Protocol):
    def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> AsyncIterator[StreamEvent]: ...


@dataclass(frozen=True)
class AgentText:
    text: str


@dataclass(frozen=True)
class ToolExecuted:
    name: str
    arguments: str
    result: dict[str, Any]


@dataclass(frozen=True)
class Handoff:
    reason: str


@dataclass(frozen=True)
class ModelSelected:
    provider: str


AgentEvent = AgentText | ToolExecuted | Handoff | ModelSelected


class ClinicAgent:
    def __init__(
        self,
        llm: StreamingLLM,
        tools: ClinicTools,
        *,
        agent_name: str,
        clinic_name: str,
        open_hm: str,
        close_hm: str,
        now_fn: Callable[[], datetime],
        max_tool_rounds: int = 4,
        max_history: int = 24,
    ) -> None:
        self.max_history = max_history
        self.llm = llm
        self.tools = tools
        self.agent_name = agent_name
        self.clinic_name = clinic_name
        self.open_hm = open_hm
        self.close_hm = close_hm
        self.now_fn = now_fn
        self.max_tool_rounds = max_tool_rounds

    def system_message(self) -> dict[str, Any]:
        return {
            "role": "system",
            "content": render_system_prompt(
                agent_name=self.agent_name, clinic_name=self.clinic_name, now=self.now_fn(),
                open_hm=self.open_hm, close_hm=self.close_hm,
                doctors=[(d.id, d.name, d.specialty) for d in self.tools.repo.list_doctors()],
            ),
        }

    def recent(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The last `max_history` messages, cut at a user turn so a tool call is never
        separated from its result. Keeps prompts small, which matters on free tiers."""
        msgs = [m for m in history if m["role"] != "system"]
        if len(msgs) <= self.max_history:
            return msgs
        window = msgs[-self.max_history:]
        for i, m in enumerate(window):
            if m["role"] == "user":
                return window[i:]
        return window

    async def respond(
        self, history: list[dict[str, Any]], user_text: str
    ) -> AsyncIterator[AgentEvent]:
        history.append({"role": "user", "content": user_text})

        for _ in range(self.max_tool_rounds + 1):
            # Refresh the clock in the system prompt every round; calls can span midnight.
            messages = [self.system_message(), *self.recent(history)]
            calls = None
            async for event in self.llm.stream(messages, self.tools.schemas):
                if isinstance(event, TextDelta):
                    yield AgentText(event.text)
                elif isinstance(event, ToolCallsReady):
                    calls = event.calls
                elif isinstance(event, ProviderUsed):
                    yield ModelSelected(event.name)

            if not calls:
                return

            # Tools run synchronously so a barge-in cannot cancel a booking half-way, and the
            # assistant tool-call message and its results land in history together.
            results = [(call, self.tools.execute(call.name, call.arguments)) for call in calls]
            history.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.name, "arguments": c.arguments}}
                    for c in calls
                ],
            })
            history.extend(
                {"role": "tool", "tool_call_id": c.id, "content": json.dumps(r, ensure_ascii=False)}
                for c, r in results
            )
            for call, result in results:
                yield ToolExecuted(call.name, call.arguments, result)
                if call.name == HANDOFF_TOOL and result.get("status") == "transferring":
                    yield Handoff(result.get("reason", ""))

        yield Handoff("tool loop limit reached")
