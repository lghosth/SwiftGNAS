from __future__ import annotations
import json
import os
import socket
import sys
import time
import traceback
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO
from swiftgnas.app.experiments._json import to_json_safe
from swiftgnas.app.experiments.artifacts import atomic_write_json


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def append_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("a", encoding="utf-8") as handle:
        for record in records:
            json.dump(
                to_json_safe(record, path_encoder=str, context="jsonl record"),
                handle,
                ensure_ascii=False,
                sort_keys=True,
            )
            handle.write("\n")
            count += 1
        handle.flush()
        os.fsync(handle.fileno())
    return count


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    records: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if not isinstance(record, dict):
                raise ValueError(f"JSONL record must be an object: {source}:{line_number}")
            records.append(record)
    return records


@dataclass(frozen=True, slots=True)
class RecordStore:
    path: Path
    key: str

    def __init__(self, path: str | Path, *, key: str) -> None:
        object.__setattr__(self, "path", Path(path))
        object.__setattr__(self, "key", key)

    def initialize(self, *, resume: bool) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not resume:
            self.path.write_text("", encoding="utf-8")

    def append(self, record: Mapping[str, Any]) -> None:
        self.append_many([record])

    def append_many(self, records: Iterable[Mapping[str, Any]]) -> int:
        return append_jsonl(self.path, records)

    def load_records(self) -> list[dict[str, Any]]:
        return load_jsonl(self.path)

    def completed_keys(self) -> set[Any]:
        keys: set[Any] = set()
        for record in self.load_records():
            if self.key in record:
                keys.add(record[self.key])
        return keys


class ExperimentRun:
    def __init__(
        self,
        run_dir: str | Path,
        *,
        name: str,
        argv: Iterable[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        status_path: str | Path | None = None,
        events_path: str | Path | None = None,
        resume: bool = False,
        stream: TextIO | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.name = name
        self.argv = list(argv if argv is not None else sys.argv)
        self.metadata = dict(metadata or {})
        self.status_path = Path(status_path) if status_path is not None else self.run_dir / "status.json"
        self.events_path = Path(events_path) if events_path is not None else self.run_dir / "events.jsonl"
        self.resume = resume
        self.stream = stream if stream is not None else sys.stdout
        self.started_at = utc_now_iso()
        self.finished_at: str | None = None
        self.started_perf = time.perf_counter()
        self.status = "created"

    def __enter__(self) -> ExperimentRun:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if not self.resume:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            self.events_path.write_text("", encoding="utf-8")
        self.status = "running"
        self._write_status("running")
        self.event("run_start")
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any) -> bool:
        if exc is None:
            status = "completed"
            error = None
        elif exc_type is KeyboardInterrupt:
            status = "interrupted"
            error = _format_error(exc_type, exc, tb)
        else:
            status = "failed"
            error = _format_error(exc_type, exc, tb)
        self.finished_at = utc_now_iso()
        self.status = status
        self.event(f"run_{status}", error=error)
        self._write_status(status, error=error)
        return False

    @property
    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.started_perf

    def event(self, event: str, **payload: Any) -> None:
        record = {
            "schema_version": 1,
            "event": event,
            "time": utc_now_iso(),
            "elapsed_seconds": self.elapsed_seconds,
            **payload,
        }
        append_jsonl(self.events_path, [record])

    def print_progress(self, message: str) -> None:
        print(message, file=self.stream, flush=True)

    def write_json(self, path: str | Path, data: Mapping[str, Any]) -> None:
        atomic_write_json(path, to_json_safe(data, path_encoder=str, context="experiment result"))

    def _write_status(self, status: str, *, error: str | None = None) -> None:
        payload = {
            "schema_version": 1,
            "name": self.name,
            "status": status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_seconds": self.elapsed_seconds,
            "run_dir": self.run_dir.as_posix(),
            "status_path": self.status_path.as_posix(),
            "events_path": self.events_path.as_posix(),
            "argv": self.argv,
            "cwd": Path.cwd().as_posix(),
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "metadata": self.metadata,
            "error": error,
        }
        atomic_write_json(self.status_path, to_json_safe(payload, path_encoder=str, context="status"))


class ProgressReporter:
    def __init__(self, run: ExperimentRun, *, total: int, print_every: int = 1) -> None:
        self.run = run
        self.total = total
        self.print_every = max(0, int(print_every))

    def start(self, unit: str, unit_id: Any, *, completed: int, **payload: Any) -> None:
        self.run.event(f"{unit}_start", unit=unit, unit_id=unit_id, completed=completed, total=self.total, **payload)

    def done(self, unit: str, unit_id: Any, *, completed: int, **payload: Any) -> None:
        elapsed = self.run.elapsed_seconds
        eta = _estimate_eta(elapsed, completed, self.total)
        self.run.event(
            f"{unit}_done",
            unit=unit,
            unit_id=unit_id,
            completed=completed,
            total=self.total,
            eta_seconds=eta,
            **payload,
        )
        if self.print_every and (completed % self.print_every == 0 or completed == self.total):
            eta_text = "unknown" if eta is None else f"{eta:.1f}s"
            self.run.print_progress(f"progress {unit}s={completed}/{self.total} elapsed={elapsed:.1f}s eta={eta_text}")

    def skipped(self, unit: str, unit_id: Any, *, completed: int, **payload: Any) -> None:
        self.run.event(f"{unit}_skipped", unit=unit, unit_id=unit_id, completed=completed, total=self.total, **payload)


def _estimate_eta(elapsed: float, completed: int, total: int) -> float | None:
    if completed <= 0 or total <= completed:
        return 0.0 if total <= completed else None
    return elapsed / completed * (total - completed)


def _format_error(exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any) -> str | None:
    if exc_type is None:
        return None
    return "".join(traceback.format_exception(exc_type, exc, tb))
