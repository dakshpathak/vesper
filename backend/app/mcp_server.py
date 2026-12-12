"""Vesper's clinic tools as a Model Context Protocol (MCP) server.

The same validated tools the voice agent uses (doctor list, availability, booking,
cancellation and knowledge-base search) become available to any MCP client: Claude Desktop,
Cursor, or another agent. One implementation, two front ends: a phone line and MCP.

Run over stdio:   uv run python -m app.mcp_server
Claude Desktop config (claude_desktop_config.json):
  {"mcpServers": {"vesper": {"command": "uv",
     "args": ["--directory", "/path/to/vesper/backend", "run", "python", "-m", "app.mcp_server"]}}}
"""

import json
from datetime import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from app.agent.tools import ClinicTools
from app.config import Settings, get_settings
from app.container import clinic_clock
from app.domain.clinic import ClinicHours, ClinicRepository
from app.knowledge.factory import build_retriever


def build_server(settings: Settings | None = None, tools: ClinicTools | None = None) -> MCPServer:
    settings = settings or get_settings()
    if tools is None:
        hours = ClinicHours(time.fromisoformat(settings.clinic_open),
                            time.fromisoformat(settings.clinic_close), settings.slot_minutes)
        repo = ClinicRepository(settings.database_path, hours)
        repo.seed_demo_doctors()
        tools = ClinicTools(repo, clinic_clock(settings.timezone),
                            settings.booking_horizon_days, knowledge=build_retriever(settings))

    mcp = MCPServer(
        "vesper",
        instructions=(
            f"Front-desk tools for {settings.clinic_name}: look up doctors and free slots, "
            "book or cancel appointments, and search the clinic knowledge base. Dates are "
            "YYYY-MM-DD and times HH:MM (24h) in the clinic's local time."
        ),
    )

    def run(name: str, **args: Any) -> dict:
        # Route through ClinicTools.execute so MCP calls get exactly the same validation
        # and error messages as the voice agent's tool calls.
        return tools.execute(name, json.dumps(args))

    @mcp.tool()
    def list_doctors() -> dict:
        """List the clinic's doctors with their id and specialty."""
        return run("list_doctors")

    @mcp.tool()
    def check_availability(doctor_id: str, date: str) -> dict:
        """Free appointment times (HH:MM, 24h) for a doctor on a date (YYYY-MM-DD)."""
        return run("check_availability", doctor_id=doctor_id, date=date)

    @mcp.tool()
    def book_appointment(doctor_id: str, date: str, time: str, patient_name: str,
                         phone: str) -> dict:
        """Book a slot. Only call after the patient has confirmed every detail.
        phone must be a 10-digit Indian mobile number."""
        return run("book_appointment", doctor_id=doctor_id, date=date, time=time,
                   patient_name=patient_name, phone=phone)

    @mcp.tool()
    def cancel_appointment(booking_id: str, phone: str) -> dict:
        """Cancel a booking with its 6-digit id and the mobile number it was booked with."""
        return run("cancel_appointment", booking_id=booking_id, phone=phone)

    if tools.knowledge is not None:
        @mcp.tool()
        def search_knowledge(query: str) -> dict:
            """Search the clinic knowledge base (fees, insurance, parking, policies, lab
            preparation, services). Returns cited passages, or found=false if nothing
            relevant exists."""
            return run("search_knowledge", query=query)

        kb_dir = Path(settings.rag_knowledge_dir)

        @mcp.resource("knowledge://documents")
        def knowledge_documents() -> str:
            """Index of the knowledge base documents."""
            return "\n".join(sorted(p.name for p in kb_dir.glob("*.md")))

        @mcp.resource("knowledge://documents/{name}")
        def knowledge_document(name: str) -> str:
            """The full text of one knowledge base document."""
            path = (kb_dir / name).resolve()
            if path.parent != kb_dir.resolve() or path.suffix != ".md" or not path.is_file():
                raise ValueError(f"unknown document: {name}")
            return path.read_text(encoding="utf-8")

    return mcp


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
