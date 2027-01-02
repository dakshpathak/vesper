"""Tools the agent can call. Every argument is validated before it touches the database,
and every failure goes back to the model as a structured error it can recover from,
never as an exception that ends the call."""

import json
import re
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.domain.clinic import ClinicRepository, SlotUnavailable, UnknownDoctor
from app.knowledge.retriever import HybridRetriever

HANDOFF_TOOL = "handoff_to_human"


def normalize_indian_mobile(raw: str) -> str:
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if not re.fullmatch(r"[6-9]\d{9}", digits):
        raise ValueError("must be a valid 10-digit Indian mobile number")
    return digits


class _DateArg(BaseModel):
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")

    @field_validator("date")
    @classmethod
    def _real_date(cls, v: str) -> str:
        # The pattern lets "2026-02-30" through; reject it here so the model gets an
        # error it can fix instead of the handler raising mid-call.
        try:
            date.fromisoformat(v)
        except ValueError:
            raise ValueError("not a real calendar date") from None
        return v

    def as_date(self) -> date:
        return date.fromisoformat(self.date)


class CheckAvailabilityArgs(_DateArg):
    doctor_id: str


class BookAppointmentArgs(_DateArg):
    doctor_id: str
    time: str = Field(pattern=r"^\d{2}:\d{2}$")
    patient_name: str = Field(min_length=2, max_length=80)
    phone: str

    @field_validator("time")
    @classmethod
    def _real_time(cls, v: str) -> str:
        hours, minutes = map(int, v.split(":"))
        if hours > 23 or minutes > 59:
            raise ValueError("not a real 24-hour time")
        return v

    @field_validator("phone")
    @classmethod
    def _phone(cls, v: str) -> str:
        return normalize_indian_mobile(v)

    @field_validator("patient_name")
    @classmethod
    def _name(cls, v: str) -> str:
        # min_length runs before this, on the raw string, so "   " would pass it and
        # book a slot under an empty name. Check the length again after collapsing.
        name = " ".join(v.split())
        if len(name) < 2:
            raise ValueError("patient_name must have at least 2 non-space characters")
        return name


class CancelAppointmentArgs(BaseModel):
    booking_id: str = Field(pattern=r"^\d{6}$")
    phone: str

    @field_validator("phone")
    @classmethod
    def _phone(cls, v: str) -> str:
        return normalize_indian_mobile(v)


class SearchKnowledgeArgs(BaseModel):
    query: str = Field(min_length=2, max_length=300)


class HandoffArgs(BaseModel):
    reason: str = Field(min_length=2, max_length=200)


def _fn(name: str, description: str, model: type[BaseModel] | None) -> dict[str, Any]:
    params = (
        model.model_json_schema() if model else {"type": "object", "properties": {}}
    )
    params.pop("title", None)
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": params}}


class ClinicTools:
    def __init__(
        self,
        repo: ClinicRepository,
        now_fn: Callable[[], datetime],
        horizon_days: int = 30,
        publish: Callable[[dict[str, Any]], None] | None = None,
        knowledge: HybridRetriever | None = None,
    ) -> None:
        self.repo = repo
        self.knowledge = knowledge
        self.now_fn = now_fn
        self.horizon_days = horizon_days
        self.publish = publish or (lambda event: None)
        self._handlers: dict[str, tuple[type[BaseModel] | None, Callable[..., dict]]] = {
            "list_doctors": (None, self._list_doctors),
            "check_availability": (CheckAvailabilityArgs, self._check_availability),
            "book_appointment": (BookAppointmentArgs, self._book),
            "cancel_appointment": (CancelAppointmentArgs, self._cancel),
            HANDOFF_TOOL: (HandoffArgs, self._handoff),
        }
        if knowledge is not None:
            self._handlers["search_knowledge"] = (SearchKnowledgeArgs, self._search_knowledge)

    @property
    def schemas(self) -> list[dict[str, Any]]:
        schemas = [
            _fn("list_doctors", "List the clinic's doctors with their id and specialty.", None),
            _fn("check_availability",
                "Get free appointment times (HH:MM, 24h) for a doctor on a date (YYYY-MM-DD).",
                CheckAvailabilityArgs),
            _fn("book_appointment",
                "Book a slot. Only call after the caller has confirmed every detail.",
                BookAppointmentArgs),
            _fn("cancel_appointment",
                "Cancel a booking using its 6-digit booking id and the mobile number it was "
                "booked with.", CancelAppointmentArgs),
            _fn(HANDOFF_TOOL,
                "Transfer the call to clinic staff: medical questions, emergencies, billing, "
                "complaints, the caller asks for a person, or you cannot help.", HandoffArgs),
        ]
        if self.knowledge is not None:
            schemas.append(_fn(
                "search_knowledge",
                "Search the clinic's knowledge base for facts about fees, insurance, payment, "
                "address, parking, opening hours, policies, lab tests and preparation, "
                "vaccinations, reports and services. Use it before answering any such question.",
                SearchKnowledgeArgs))
        return schemas

    def execute(self, name: str, raw_arguments: str) -> dict[str, Any]:
        if name not in self._handlers:
            return {"error": f"unknown tool '{name}'"}
        model, handler = self._handlers[name]
        try:
            data = json.loads(raw_arguments or "{}")
            if not isinstance(data, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            return {"error": f"invalid JSON arguments: {exc}"}
        try:
            args = model.model_validate(data) if model else None
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
            )
            return {"error": f"invalid arguments: {problems}"}
        try:
            return handler(args) if model else handler()
        except UnknownDoctor:
            return {"error": "unknown doctor_id; call list_doctors to get valid ids"}

    # --- handlers ---

    def _check_date(self, day: date) -> str | None:
        today = self.now_fn().date()
        if day < today:
            return "that date is in the past"
        if day > today + timedelta(days=self.horizon_days):
            return f"bookings open only {self.horizon_days} days ahead"
        if not self.repo.hours.slots_for(day):
            return "the clinic is closed on that day (Sundays)"
        return None

    def _list_doctors(self) -> dict:
        return {"doctors": [d.__dict__ for d in self.repo.list_doctors()]}

    def _check_availability(self, args: CheckAvailabilityArgs) -> dict:
        day = args.as_date()
        if problem := self._check_date(day):
            return {"error": problem}
        slots = self.repo.available_slots(args.doctor_id, day, self.now_fn())
        return {"doctor_id": args.doctor_id, "date": args.date, "free_times": slots}

    def _book(self, args: BookAppointmentArgs) -> dict:
        day = args.as_date()
        if problem := self._check_date(day):
            return {"error": problem}
        try:
            booking = self.repo.book(args.doctor_id, day, args.time, args.patient_name,
                                     args.phone, self.now_fn())
        except SlotUnavailable:
            free = self.repo.available_slots(args.doctor_id, day, self.now_fn())
            return {"error": "that time is not available", "free_times": free}
        doctor = self.repo.get_doctor(args.doctor_id)
        self.publish({"type": "booking_created", "booking": booking.as_dict(),
                      "doctor": doctor.name})
        return {"status": "booked", "booking_id": booking.id, "doctor": doctor.name,
                "date": booking.date, "time": booking.time}

    def _cancel(self, args: CancelAppointmentArgs) -> dict:
        if self.repo.cancel(args.booking_id, args.phone):
            self.publish({"type": "booking_cancelled", "booking_id": args.booking_id})
            return {"status": "cancelled", "booking_id": args.booking_id}
        return {"error": "no active booking found for that id and mobile number"}

    def _search_knowledge(self, args: SearchKnowledgeArgs) -> dict:
        assert self.knowledge is not None
        result = self.knowledge.search(args.query)
        self.publish({"type": "knowledge_search", "query": result.query,
                      "grounded": result.grounded, "latency_ms": round(result.latency_ms, 1),
                      "sources": [p.chunk.citation for p in result.passages]})
        if not result.grounded:
            return {"found": False,
                    "note": "Nothing in the clinic's knowledge base answers this. Do not "
                            "guess. Say you don't have that information and offer to "
                            "connect the caller to staff."}
        return {"found": True, "passages": [p.as_tool_result() for p in result.passages],
                "note": "Answer only from these passages, in one or two spoken sentences."}

    def _handoff(self, args: HandoffArgs) -> dict:
        return {"status": "transferring", "reason": args.reason}
