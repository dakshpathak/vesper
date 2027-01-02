from datetime import date

import pytest

from app.agent.tools import normalize_indian_mobile
from app.domain.clinic import SlotUnavailable
from tests.conftest import NOW


def test_slots_skip_past_times_today(repo):
    slots = repo.available_slots("dr-mehta", NOW.date(), NOW)
    assert slots[0] == "11:30"  # 11:05 now; 10:00-11:00 already gone
    assert slots[-1] == "16:30"


def test_closed_on_sunday(repo):
    assert repo.available_slots("dr-mehta", date(2026, 12, 20), NOW) == []


def test_double_booking_is_impossible(repo):
    day = date(2026, 12, 15)
    repo.book("dr-mehta", day, "10:00", "Ravi", "9876543210", NOW)
    with pytest.raises(SlotUnavailable):
        repo.book("dr-mehta", day, "10:00", "Priya", "9123456780", NOW)
    assert "10:00" not in repo.available_slots("dr-mehta", day, NOW)


def test_cancel_frees_slot_and_needs_matching_phone(repo):
    day = date(2026, 12, 15)
    b = repo.book("dr-iyer", day, "12:00", "Ravi", "9876543210", NOW)
    assert repo.cancel(b.id, "9000000000") is False
    assert repo.cancel(b.id, "9876543210") is True
    assert "12:00" in repo.available_slots("dr-iyer", day, NOW)


@pytest.mark.parametrize("raw,expected", [
    ("98765 43210", "9876543210"), ("+91-98765-43210", "9876543210"), ("09876543210", "9876543210"),
])
def test_mobile_normalization(raw, expected):
    assert normalize_indian_mobile(raw) == expected


@pytest.mark.parametrize("raw", ["12345", "5876543210", "98765432101"])
def test_mobile_rejects_invalid(raw):
    with pytest.raises(ValueError):
        normalize_indian_mobile(raw)


def test_tool_errors_are_returned_not_raised(tools):
    assert "error" in tools.execute("book_appointment", "not json")
    assert "error" in tools.execute("nope", "{}")
    bad_phone = tools.execute("book_appointment", '{"doctor_id":"dr-mehta","date":"2026-12-15",'
                                                  '"time":"10:00","patient_name":"Ravi","phone":"123"}')
    assert "phone" in bad_phone["error"]
    past = tools.execute("check_availability", '{"doctor_id":"dr-mehta","date":"2026-12-01"}')
    assert past == {"error": "that date is in the past"}
    unknown = tools.execute("check_availability", '{"doctor_id":"dr-who","date":"2026-12-15"}')
    assert "list_doctors" in unknown["error"]


@pytest.mark.parametrize("day", ["2026-02-30", "2026-12-32", "2026-13-01"])
def test_impossible_dates_are_argument_errors(tools, day):
    check = tools.execute("check_availability", f'{{"doctor_id":"dr-mehta","date":"{day}"}}')
    assert "not a real calendar date" in check["error"]
    book = tools.execute("book_appointment", f'{{"doctor_id":"dr-mehta","date":"{day}",'
                         '"time":"10:00","patient_name":"Ravi","phone":"9876543210"}')
    assert "not a real calendar date" in book["error"]


@pytest.mark.parametrize("slot", ["25:00", "10:75"])
def test_impossible_times_are_argument_errors(tools, slot):
    book = tools.execute("book_appointment", '{"doctor_id":"dr-mehta","date":"2026-12-15",'
                         f'"time":"{slot}","patient_name":"Ravi","phone":"9876543210"}}')
    assert "not a real 24-hour time" in book["error"]


@pytest.mark.parametrize("name", ["   ", "\\t\\n ", " R  "])
def test_blank_patient_names_are_argument_errors(tools, repo, name):
    book = tools.execute("book_appointment", '{"doctor_id":"dr-mehta","date":"2026-12-15",'
                         f'"time":"10:00","patient_name":"{name}","phone":"9876543210"}}')
    assert "patient_name" in book["error"]
    assert repo.list_bookings() == []


def test_patient_name_whitespace_is_collapsed(tools, repo):
    book = tools.execute("book_appointment", '{"doctor_id":"dr-mehta","date":"2026-12-15",'
                         '"time":"10:00","patient_name":"  Ravi \\t Kumar ","phone":"9876543210"}')
    assert book["status"] == "booked"
    assert repo.list_bookings()[0].patient_name == "Ravi Kumar"


def test_booking_taken_slot_suggests_alternatives(tools):
    args = ('{"doctor_id":"dr-khan","date":"2026-12-15","time":"10:00",'
            '"patient_name":"Ravi Kumar","phone":"9876543210"}')
    assert tools.execute("book_appointment", args)["status"] == "booked"
    again = tools.execute("book_appointment", args)
    assert again["error"] == "that time is not available"
    assert "10:30" in again["free_times"]


def test_schedule_marks_free_booked_and_past(repo):
    repo.book("dr-mehta", NOW.date(), "12:00", "Ravi", "9876543210", NOW)
    grid = repo.schedule(NOW.date(), NOW)
    mehta = next(d for d in grid if d["doctor"]["id"] == "dr-mehta")
    status = {s["time"]: s["status"] for s in mehta["slots"]}
    assert status["10:00"] == "past" and status["12:00"] == "booked" and status["12:30"] == "free"


@pytest.mark.parametrize("text,dropped", [
    ("Thank you.", True), ("Thanks for watching!", True), ("Please subscribe to my channel", True), ("", True),
    ("I need an appointment tomorrow", False), ("Thank you, can I book for Monday?", False),
])
def test_hallucination_filter(text, dropped):
    from app.speech.stt import is_probable_hallucination

    assert is_probable_hallucination(text) is dropped
