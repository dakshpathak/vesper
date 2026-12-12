from app.agent.agent import AgentText, Handoff, ModelSelected, ToolExecuted
from app.llm import ProviderUsed
from tests.conftest import make_agent
from tests.fakes import ScriptedLLM, call_tool, say


async def run(agent, history, text):
    return [e async for e in agent.respond(history, text)]


async def test_books_appointment_through_tool_loop(tools, repo):
    llm = ScriptedLLM([
        [ProviderUsed("groq"), *call_tool(
            "book_appointment", doctor_id="dr-mehta", date="2026-12-15", time="10:30",
            patient_name="Ravi Kumar", phone="98765 43210")],
        say("Your appointment is booked."),
    ])
    history = []
    events = await run(make_agent(llm, tools), history, "yes, please book it")

    assert events[0] == ModelSelected("groq")
    executed = [e for e in events if isinstance(e, ToolExecuted)][0]
    assert executed.result["status"] == "booked"
    assert [e.text for e in events if isinstance(e, AgentText)] == ["Your appointment is booked."]
    assert repo.list_bookings()[0].phone == "9876543210"

    # History: user, assistant tool call, tool result. Final text is the caller's to append.
    assert [m["role"] for m in history] == ["user", "assistant", "tool"]
    # Second request carried the tool result back to the model.
    assert llm.requests[1][-1]["role"] == "tool"
    assert llm.requests[1][0]["role"] == "system"


async def test_system_prompt_has_today_and_rules(tools):
    llm = ScriptedLLM([say("ok")])
    await run(make_agent(llm, tools), [], "hello")
    system = llm.requests[0][0]["content"]
    assert "2026-12-14" in system and "Monday" in system
    assert "handoff_to_human" in system


async def test_handoff_event(tools):
    llm = ScriptedLLM([call_tool("handoff_to_human", reason="chest pain emergency"),
                       say("Please call 112 right now.")])
    events = await run(make_agent(llm, tools), [], "I have severe chest pain")
    assert Handoff("chest pain emergency") in events


async def test_tool_loop_is_bounded(tools):
    llm = ScriptedLLM([call_tool("list_doctors")] * 10)
    events = await run(make_agent(llm, tools), [], "loop forever")
    assert events[-1] == Handoff("tool loop limit reached")
    assert len(llm.requests) == 5


async def test_doctors_are_in_the_prompt(tools):
    llm = ScriptedLLM([say("ok")])
    await run(make_agent(llm, tools), [], "hello")
    system = llm.requests[0][0]["content"]
    assert "dr-iyer: Dr. Kavya Iyer, Pediatrician" in system


def test_history_is_trimmed_at_a_user_turn(tools):
    agent = make_agent(ScriptedLLM([]), tools)
    agent.max_history = 4
    history = [
        {"role": "user", "content": "1"}, {"role": "assistant", "content": "a"},
        {"role": "user", "content": "2"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "x"}]},
        {"role": "tool", "tool_call_id": "x", "content": "{}"},
        {"role": "assistant", "content": "b"},
    ]
    recent = agent.recent(history)
    assert recent[0]["role"] == "user"
    assert {"role": "tool", "tool_call_id": "x", "content": "{}"} in recent or recent == []


def test_groq_fallback_models_become_separate_providers():
    import httpx

    from app.config import Settings
    from app.container import build_providers

    s = Settings(_env_file=None, groq_api_key="k", groq_model="openai/gpt-oss-120b",
                 ollama_enabled=True, openrouter_api_key=None)
    names = [p.name for p in build_providers(s, httpx.AsyncClient())]
    assert names[0] == "groq" and names[-1] == "ollama"
    assert "groq:llama-3.3-70b-versatile" in names and "groq:llama-3.1-8b-instant" in names
