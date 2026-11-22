from __future__ import annotations
import json
import time
import uuid
from collections import defaultdict
from pathlib import Path
from swiftgnas.execution.trainers.telemetry_journal import _write_fresh, journal_directory

SCHEMA = "unisearch.collection.dispatch.v1"
COVERED_STAGES = frozenset({"search", "final"})


def declare_dispatch(*, stage: str, instance_ids, owners: dict | None = None, metadata: dict | None = None):
    directory = journal_directory()
    if directory is None:
        return
    ids = list(instance_ids)
    if stage not in COVERED_STAGES or any((not isinstance(i, str) or not i for i in ids)):
        raise ValueError("dispatch declaration requires a stage and nonempty string instances")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate dispatch instances")
    if owners is not None and (set(owners) != set(ids) or any((type(w) is not int or w < 0 for w in owners.values()))):
        raise ValueError("dispatch owner vector differs from instances")
    from swiftgnas.execution.trainers.run_telemetry import clock_id

    _write_fresh(
        Path(directory) / f"{uuid.uuid4().hex}.dispatch.json",
        {
            "schema_version": SCHEMA,
            "stage": stage,
            "instance_ids": ids,
            "owners": owners,
            "metadata": dict(metadata or {}),
            "clock_id": clock_id(),
            "declared_monotonic_ns": time.monotonic_ns(),
            "boundary": "driver accepted vector before execution; not worker receipt",
        },
    )


def reconcile_dispatches(directory: Path) -> dict:
    from swiftgnas.execution.trainers.run_telemetry import validate_observation

    directory = Path(directory)
    arm = json.loads((directory / "arm_start.json").read_text())
    cutoff = time.monotonic_ns()
    terminal_path = directory / "arm_terminal.json"
    if terminal_path.exists():
        cutoff = min(cutoff, json.loads(terminal_path.read_text())["ended_monotonic_ns"])
    declarations = defaultdict(list)
    entered = defaultdict(list)
    finished = defaultdict(list)
    uncovered = set()
    errors = []
    files = sorted(directory.glob("*.dispatch.json"))
    for path in files:
        record = json.loads(path.read_text())
        ids = record.get("instance_ids", [])
        if (
            record.get("schema_version") != SCHEMA
            or record.get("stage") not in COVERED_STAGES
            or (not isinstance(ids, list))
            or any((not isinstance(i, str) or not i for i in ids))
            or (len(set(ids)) != len(ids))
            or (record.get("clock_id") != arm["clock_id"])
            or (type(record.get("declared_monotonic_ns")) is not int)
            or (not arm["started_monotonic_ns"] <= record["declared_monotonic_ns"] <= cutoff)
        ):
            raise ValueError("invalid dispatch declaration")
        owners = record.get("owners")
        if owners is not None and (
            set(owners) != set(ids) or any((type(w) is not int or w < 0 for w in owners.values()))
        ):
            raise ValueError("invalid dispatch owners")
        for instance in ids:
            declarations[f"{record['stage']}:{instance}"].append((record, instance))
    starts = {p.name.removesuffix(".start.json"): p for p in directory.glob("*.start.json")}
    observations = {p.name.removesuffix(".observations.json"): p for p in directory.glob("*.observations.json")}
    if set(observations) - set(starts):
        errors.append("orphan_observation_files")
    for prefix, path in starts.items():
        start = json.loads(path.read_text())
        stage, ids = (start["stage"], start["instance_ids"])
        if (
            start.get("schema_version") != "unisearch.collection.scope_start.v1"
            or not isinstance(stage, str)
            or (not stage)
            or (not isinstance(ids, list))
            or any((not isinstance(i, str) or not i for i in ids))
            or (type(start.get("worker_id")) is not int)
            or (start["worker_id"] < 0)
            or (not isinstance(start.get("scope_id"), str))
            or (not start["scope_id"])
        ):
            raise ValueError("invalid scope start identity")
        if stage not in COVERED_STAGES:
            uncovered.add(stage)
        if (
            start["clock_id"] != arm["clock_id"]
            or type(start["started_monotonic_ns"]) is not int
            or (not arm["started_monotonic_ns"] <= start["started_monotonic_ns"] <= cutoff)
            or (not ids)
            or (len(set(ids)) != len(ids))
        ):
            raise ValueError("invalid scope start")
        if stage in COVERED_STAGES:
            for instance in ids:
                entered[f"{stage}:{instance}"].append(start)
        if prefix not in observations:
            continue
        rows = json.loads(observations[prefix].read_text())["observations"]
        if sorted((r["instance_id"] for r in rows)) != sorted(ids):
            raise ValueError("closed scope observation vector differs from start")
        for row in rows:
            if type(row.get("worker_id")) is not int:
                raise ValueError("invalid observation owner type")
            validate_observation(row, instance_id=row["instance_id"], worker_id=start["worker_id"])
            if (
                row["scope_id"] != start["scope_id"]
                or row["clock_id"] != start["clock_id"]
                or row["started_monotonic_ns"] != start["started_monotonic_ns"]
                or (row["ended_monotonic_ns"] > cutoff)
                or any((e["stage"] != stage for e in row["events"]))
            ):
                raise ValueError("observation/start identity mismatch")
            if stage in COVERED_STAGES:
                finished[f"{stage}:{row['instance_id']}"].append(row)
    for key, values in declarations.items():
        if len(values) != 1:
            continue
        declaration, instance = values[0]
        for start in entered[key]:
            if start["started_monotonic_ns"] < declaration["declared_monotonic_ns"]:
                errors.append(f"scope_precedes_dispatch:{key}")
            owners = declaration["owners"]
            if owners is not None and start["worker_id"] != owners[instance]:
                errors.append(f"owner_mismatch:{key}")
    expected = set(declarations)
    observed = {key for key, rows in finished.items() if rows}
    actual_entered = {key for key, rows in entered.items() if rows}
    missing = sorted(expected - observed)
    unexpected = sorted((observed | actual_entered) - expected)
    duplicates = sorted(
        {key for collection in (declarations, entered, finished) for key, rows in collection.items() if len(rows) > 1}
    )
    return {
        "schema_version": "unisearch.collection.dispatch_reconciliation.v1",
        "coverage": "search/fresh-F; not reference/setup or whole-run acceptance",
        "declaration_file_count": len(files),
        "expected_instances": sorted(expected),
        "not_entered_instances": sorted(expected - actual_entered),
        "not_entered_meaning": "no recorded scope start; not proof of zero process/model work",
        "missing_observation_instances": missing,
        "unexpected_instances": unexpected,
        "duplicate_or_retry_instances": duplicates,
        "errors": sorted(set(errors)),
        "uncovered_stages": sorted(uncovered),
        "complete": bool(files) and (not (missing or unexpected or duplicates or errors)),
    }
