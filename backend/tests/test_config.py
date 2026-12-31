import pytest
from pydantic import ValidationError

from app.config import Settings


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_defaults_are_valid():
    s = settings()
    assert (s.clinic_open, s.clinic_close, s.slot_minutes) == ("10:00", "17:00", 30)


def test_accepts_valid_custom_hours():
    s = settings(clinic_open="08:30", clinic_close="20:00", slot_minutes=15,
                 timezone="Europe/London")
    assert s.clinic_close == "20:00"


@pytest.mark.parametrize("minutes", [0, -15])
def test_rejects_non_positive_slot_length(minutes):
    # slot_minutes=0 used to send ClinicHours.slots_for into an infinite loop.
    with pytest.raises(ValidationError, match="greater than 0"):
        settings(slot_minutes=minutes)


def test_rejects_non_positive_booking_horizon():
    with pytest.raises(ValidationError, match="greater than 0"):
        settings(booking_horizon_days=0)


@pytest.mark.parametrize("value", ["9am", "25:00", "10.30", "10", "9:30", ""])
def test_rejects_malformed_times(value):
    with pytest.raises(ValidationError, match="HH:MM"):
        settings(clinic_open=value)


@pytest.mark.parametrize("open_, close", [("17:00", "10:00"), ("10:00", "10:00")])
def test_rejects_close_not_after_open(open_, close):
    with pytest.raises(ValidationError, match="must be after clinic_open"):
        settings(clinic_open=open_, clinic_close=close)


def test_rejects_hours_shorter_than_one_slot():
    with pytest.raises(ValidationError, match="shorter than one 60-minute slot"):
        settings(clinic_open="10:00", clinic_close="10:30", slot_minutes=60)


def test_rejects_unknown_timezone():
    with pytest.raises(ValidationError, match="unknown time zone"):
        settings(timezone="Mars/Olympus_Mons")


def test_env_vars_are_validated(monkeypatch):
    monkeypatch.setenv("SLOT_MINUTES", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
