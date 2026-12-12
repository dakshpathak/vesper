from datetime import datetime, time

import pytest

from app.agent.agent import ClinicAgent
from app.agent.tools import ClinicTools
from app.domain.clinic import ClinicHours, ClinicRepository

# Monday 14 Dec 2026, 11:05 India time
NOW = datetime(2026, 12, 14, 11, 5)


def now() -> datetime:
    return NOW


@pytest.fixture
def repo() -> ClinicRepository:
    r = ClinicRepository(":memory:", ClinicHours(time(10), time(17), 30))
    r.seed_demo_doctors()
    return r


@pytest.fixture
def tools(repo) -> ClinicTools:
    return ClinicTools(repo, now, horizon_days=30)


def make_agent(llm, tools) -> ClinicAgent:
    return ClinicAgent(llm, tools, agent_name="Ava", clinic_name="Test Clinic",
                       open_hm="10:00", close_hm="17:00", now_fn=now)
