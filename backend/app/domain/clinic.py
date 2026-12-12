"""Clinic schedule and bookings, stored in SQLite.

A partial unique index guarantees one active booking per doctor per slot, so two callers
racing for the same slot can never both succeed, even across processes.
"""

import secrets
import sqlite3
import threading
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS doctors (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    specialty TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bookings (
    id TEXT PRIMARY KEY,
    doctor_id TEXT NOT NULL REFERENCES doctors(id),
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    patient_name TEXT NOT NULL,
    phone TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'booked',
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_active_slot
    ON bookings(doctor_id, date, time) WHERE status = 'booked';
"""

DEMO_DOCTORS = [
    ("dr-mehta", "Dr. Anil Mehta", "General Physician"),
    ("dr-iyer", "Dr. Kavya Iyer", "Pediatrician"),
    ("dr-khan", "Dr. Sana Khan", "Dermatologist"),
]


class SlotUnavailable(Exception):
    pass


class UnknownDoctor(Exception):
    pass


@dataclass(frozen=True)
class Doctor:
    id: str
    name: str
    specialty: str


@dataclass(frozen=True)
class Booking:
    id: str
    doctor_id: str
    date: str
    time: str
    patient_name: str
    phone: str
    status: str
    created_at: str

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ClinicHours:
    open: time
    close: time
    slot_minutes: int
    closed_weekdays: frozenset[int] = frozenset({6})  # Sunday

    def slots_for(self, day: date) -> list[time]:
        if day.weekday() in self.closed_weekdays:
            return []
        out, cursor = [], datetime.combine(day, self.open)
        end = datetime.combine(day, self.close)
        while cursor + timedelta(minutes=self.slot_minutes) <= end:
            out.append(cursor.time())
            cursor += timedelta(minutes=self.slot_minutes)
        return out


class ClinicRepository:
    def __init__(self, path: str, hours: ClinicHours) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()
        self.hours = hours

    def seed_demo_doctors(self) -> None:
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR IGNORE INTO doctors (id, name, specialty) VALUES (?, ?, ?)", DEMO_DOCTORS
            )

    def list_doctors(self) -> list[Doctor]:
        with self._lock:
            rows = self._conn.execute("SELECT id, name, specialty FROM doctors ORDER BY name")
            return [Doctor(**dict(r)) for r in rows]

    def get_doctor(self, doctor_id: str) -> Doctor:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, name, specialty FROM doctors WHERE id = ?", (doctor_id,)
            ).fetchone()
        if row is None:
            raise UnknownDoctor(doctor_id)
        return Doctor(**dict(row))

    def available_slots(self, doctor_id: str, day: date, now: datetime) -> list[str]:
        self.get_doctor(doctor_id)
        with self._lock:
            taken = {
                r["time"]
                for r in self._conn.execute(
                    "SELECT time FROM bookings"
                    " WHERE doctor_id = ? AND date = ? AND status = 'booked'",
                    (doctor_id, day.isoformat()),
                )
            }
        free = []
        for slot in self.hours.slots_for(day):
            if datetime.combine(day, slot) <= now:
                continue
            label = slot.strftime("%H:%M")
            if label not in taken:
                free.append(label)
        return free

    def book(
        self, doctor_id: str, day: date, slot: str, patient_name: str, phone: str, now: datetime
    ) -> Booking:
        if slot not in self.available_slots(doctor_id, day, now):
            raise SlotUnavailable(f"{doctor_id} {day} {slot}")
        with self._lock:
            for _ in range(5):
                booking_id = f"{secrets.randbelow(900000) + 100000}"
                try:
                    with self._conn:
                        self._conn.execute(
                            "INSERT INTO bookings (id, doctor_id, date, time, patient_name, phone,"
                            " status, created_at) VALUES (?, ?, ?, ?, ?, ?, 'booked', ?)",
                            (booking_id, doctor_id, day.isoformat(), slot, patient_name, phone,
                             now.isoformat(timespec="seconds")),
                        )
                except sqlite3.IntegrityError as exc:
                    if "bookings.id" in str(exc):
                        continue  # booking id collision, try another
                    raise SlotUnavailable(f"{doctor_id} {day} {slot}") from exc
                row = self._conn.execute(
                    "SELECT * FROM bookings WHERE id = ?", (booking_id,)
                ).fetchone()
                return Booking(**dict(row))
        raise RuntimeError("could not allocate a booking id")

    def cancel(self, booking_id: str, phone: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE bookings SET status = 'cancelled'"
                " WHERE id = ? AND phone = ? AND status = 'booked'",
                (booking_id, phone),
            )
            return cur.rowcount == 1

    def schedule(self, day: date, now: datetime) -> list[dict]:
        """Every slot for every doctor on `day`, marked free, booked or past."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, doctor_id, time, patient_name FROM bookings"
                " WHERE date = ? AND status = 'booked'", (day.isoformat(),)
            ).fetchall()
        booked = {(r["doctor_id"], r["time"]): r for r in rows}
        slots = self.hours.slots_for(day)
        out = []
        for doctor in self.list_doctors():
            cells = []
            for slot in slots:
                label = slot.strftime("%H:%M")
                hit = booked.get((doctor.id, label))
                if hit:
                    cells.append({"time": label, "status": "booked", "booking_id": hit["id"],
                                  "patient": hit["patient_name"]})
                elif datetime.combine(day, slot) <= now:
                    cells.append({"time": label, "status": "past"})
                else:
                    cells.append({"time": label, "status": "free"})
            out.append({"doctor": asdict(doctor), "slots": cells})
        return out

    def list_bookings(self, day: date | None = None) -> list[Booking]:
        query, args = "SELECT * FROM bookings", ()
        if day:
            query, args = query + " WHERE date = ?", (day.isoformat(),)
        with self._lock:
            rows = self._conn.execute(query + " ORDER BY date, time", args).fetchall()
        return [Booking(**dict(r)) for r in rows]
