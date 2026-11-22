from __future__ import annotations
import json
import os
import time
import uuid
from contextvars import ContextVar
from pathlib import Path

_DIRECTORY: ContextVar[str | None] = ContextVar("swiftgnas_collection_directory", default=None)


def journal_directory() -> str | None:
    return _DIRECTORY.get()


def telemetry_runtime_options(enabled: bool, timing_profile: str | None = None) -> dict:
    if not enabled:
        return {}
    return {
        "run_telemetry_v1": True,
        **({"timing_profile": timing_profile} if timing_profile is not None else {}),
        **({"run_telemetry_journal_dir": journal_directory()} if journal_directory() else {}),
    }


def _write_fresh(path: Path, payload: dict, *, durable: bool = True) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    with temporary.open("x") as stream:
        stream.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        if durable:
            os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()
    if not durable:
        return
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


class ArmJournal:
    def __init__(self, run_dir: Path, *, metadata: dict):
        self.directory = Path(run_dir).resolve() / "collection" / uuid.uuid4().hex
        self.metadata = metadata

    def __enter__(self):
        from swiftgnas.execution.trainers.run_telemetry import clock_id

        if journal_directory() is not None:
            raise ValueError("nested arm journals are unsupported")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.start = time.monotonic_ns()
        _write_fresh(
            self.directory / "arm_start.json",
            {
                "schema_version": "unisearch.collection.arm_journal.v1",
                "clock_id": clock_id(),
                "started_monotonic_ns": self.start,
                "started_unix_ns": time.time_ns(),
                "pid": os.getpid(),
                "metadata": self.metadata,
                "wall_scope": "arm invocation; excludes command import, dataset load and final run publication",
                "expected_vector_scope": "scope starts are entered-only; separate dispatch files declare search/fresh-F before execution",
            },
        )
        self.token = _DIRECTORY.set(str(self.directory))
        return self

    def __exit__(self, exc_type, exc, _tb):
        try:
            opened = {p.name.removesuffix(".start.json") for p in self.directory.glob("*.start.json")}
            finished = {p.name.removesuffix(".observations.json") for p in self.directory.glob("*.observations.json")}
            missing = sorted(opened - finished)
            reconciliation = None
            if any(self.directory.glob("*.dispatch.json")):
                from swiftgnas.execution.trainers.dispatch_telemetry import reconcile_dispatches

                try:
                    reconciliation = reconcile_dispatches(self.directory)
                except Exception as failure:
                    reconciliation = {"complete": False, "error": f"{type(failure).__name__}: {failure}"}
            incomplete = bool(missing) or (reconciliation is not None and (not reconciliation["complete"]))
            _write_fresh(
                self.directory / "arm_terminal.json",
                {
                    "schema_version": "unisearch.collection.arm_terminal.v1",
                    "ended_monotonic_ns": time.monotonic_ns(),
                    "status": "failed" if exc is not None else "incomplete" if incomplete else "returned",
                    "reason": None if exc_type is None else exc_type.__name__,
                    "unclosed_scope_files": missing,
                    "entered_scope_count": len(opened),
                    "scope_observations_complete": not missing,
                    **({"dispatch_reconciliation": reconciliation} if reconciliation is not None else {}),
                    "run_acceptance": "not_evaluated",
                },
            )
            if incomplete and exc is None:
                raise RuntimeError(
                    "collection journal has unclosed scopes or incomplete dispatch; refusing a complete arm"
                )
        except Exception as failure:
            if exc is None:
                raise
            exc.add_note(f"collection journal finalization also failed: {type(failure).__name__}: {failure}")
        finally:
            _DIRECTORY.reset(self.token)
        return False


class ScopeJournal:
    def __init__(self, directory: str, descriptor: dict):
        root = Path(directory)
        start = json.loads((root / "arm_start.json").read_text())
        if start["clock_id"] != descriptor["clock_id"]:
            raise ValueError("collection journal/worker clock mismatch; shared host/boot required")
        self.base = root / uuid.uuid4().hex
        self.error: OSError | None = None
        _write_fresh(
            self.base.with_suffix(".start.json"),
            {
                "schema_version": "unisearch.collection.scope_start.v1",
                **descriptor,
                "pid": os.getpid(),
                "persistence": "flush_per_event_fsync_at_scope_close_v1",
            },
            durable=False,
        )
        self.stream = self.base.with_suffix(".events.jsonl").open("x")

    def append(self, event: dict) -> None:
        if self.error is not None:
            return
        try:
            self.stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            self.stream.flush()
        except OSError as failure:
            self.error = failure

    def close(self, observations: list[dict]) -> None:
        try:
            if self.error is None:
                self.stream.flush()
                os.fsync(self.stream.fileno())
        except OSError as failure:
            self.error = failure
        finally:
            try:
                self.stream.close()
            except OSError as failure:
                self.error = self.error or failure
        if self.error is not None:
            raise self.error
        _write_fresh(self.base.with_suffix(".observations.json"), {"observations": observations})
