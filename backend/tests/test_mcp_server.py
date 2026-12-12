import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from app.agent.tools import ClinicTools  # noqa: E402
from app.config import Settings  # noqa: E402
from app.knowledge.documents import load_directory  # noqa: E402
from app.knowledge.embeddings import HashingEmbedder  # noqa: E402
from app.knowledge.retriever import HybridRetriever  # noqa: E402
from app.knowledge.store import MemoryVectorStore  # noqa: E402
from app.mcp_server import build_server  # noqa: E402
from tests.conftest import now  # noqa: E402

KB = Path(__file__).resolve().parents[1] / "knowledge"


@pytest.fixture
def server(repo):
    knowledge = HybridRetriever(HashingEmbedder(), MemoryVectorStore(), min_similarity=0.3)
    knowledge.index(load_directory(KB))
    tools = ClinicTools(repo, now, knowledge=knowledge)
    return build_server(Settings(rag_knowledge_dir=str(KB)), tools)


def payload(result) -> dict:
    return json.loads(result.content[0].text)


async def test_lists_tools_and_books_over_mcp(server):
    async with Client(server) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        assert names == {"list_doctors", "check_availability", "book_appointment",
                         "cancel_appointment", "search_knowledge"}

        slots = payload(await client.call_tool(
            "check_availability", {"doctor_id": "dr-iyer", "date": "2026-12-15"}))
        assert "10:00" in slots["free_times"]

        booked = payload(await client.call_tool("book_appointment", {
            "doctor_id": "dr-iyer", "date": "2026-12-15", "time": "10:00",
            "patient_name": "Riya Sharma", "phone": "98765 43210"}))
        assert booked["status"] == "booked" and len(booked["booking_id"]) == 6

        again = payload(await client.call_tool("book_appointment", {
            "doctor_id": "dr-iyer", "date": "2026-12-15", "time": "10:00",
            "patient_name": "Someone Else", "phone": "9876543211"}))
        assert again["error"] == "that time is not available"


async def test_validation_errors_come_back_as_data(server):
    async with Client(server) as client:
        bad = payload(await client.call_tool("cancel_appointment",
                                             {"booking_id": "12", "phone": "123"}))
        assert bad["error"].startswith("invalid arguments")


async def test_knowledge_search_and_resources(server):
    async with Client(server) as client:
        hit = payload(await client.call_tool("search_knowledge", {"query": "Do you take UPI?"}))
        assert hit["found"] and hit["passages"][0]["source"].startswith("fees-and-payments.md")

        index = await client.read_resource("knowledge://documents")
        assert "fees-and-payments.md" in index.contents[0].text
        doc = await client.read_resource("knowledge://documents/clinic-info.md")
        assert "Parking" in doc.contents[0].text
