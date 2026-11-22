from __future__ import annotations
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import uuid
from contextvars import ContextVar
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from torch.cuda import Event


class _Span(TypedDict, total=False):
    category: str | None
    subtype: str
    role: str
    seconds: float
    first: Event
    last: Event
    stream: str


MODE = "async_breakdown_v1"
SCHEMA = "unisearch.native_profile.v1"
_CURRENT: ContextVar[Profile | None] = ContextVar("native_timing_profile", default=None)


def configure(config, mode, directory, run_id, system):
    requested = mode or config.get("timing_profile")
    if requested is None:
        return None
    if requested != MODE or not directory or (not run_id) or (system not in {"fg", "ca", "pg"}):
        raise ValueError("native profiling requires async_breakdown_v1, export directory, run identity and system")
    spec = {
        "mode": MODE,
        "directory": str(Path(directory).resolve() / "timing_workers"),
        "run_id": str(run_id),
        "system": system,
    }
    config["native_timing_profile"] = spec
    return spec


class Profile:
    def __init__(self, spec, *, worker_id, device, stage, context):
        if spec.get("mode") != MODE:
            raise ValueError("unknown native timing profile")
        self.spec = dict(spec)
        self.worker_id, self.device, self.stage = (worker_id, str(device), str(stage))
        self.context = context
        self.native_stats = None
        self.scope = uuid.uuid4().hex
        self.pending, self.stack, self.records = ([], [], [])
        self.boundary = 0
        self.start = time.monotonic_ns()
        self.clock_id = (
            f"{socket.gethostname()}:{Path('/proc/sys/kernel/random/boot_id').read_text().strip()}:monotonic_ns"
        )

    def call(self, category, subtype, function, *args, cuda=True, **kwargs):
        span: _Span = {"category": category, "subtype": subtype, "role": "leaf" if category else "parent"}
        if self.stack:
            self.stack[-1]["role"] = "parent"
        self.stack.append(span)
        try:
            if cuda and self.device.startswith("cuda"):
                import torch

                stream = torch.cuda.current_stream(self.device)
                first, last = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                first.record(stream)
                span.update(first=first, last=last, stream=str(stream.cuda_stream))
            begin = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                span["seconds"] = time.perf_counter() - begin
                primary = sys.exc_info()[1]
                try:
                    if "last" in span:
                        span["last"].record(stream)
                    self.pending.append(span)
                except Exception as failure:
                    if primary is None:
                        raise
                    primary.add_note(f"native timing span close failed: {failure}")
        finally:
            self.stack.pop()

    def boundary_flush(self, partial=False):
        grouped = {}
        for span in self.pending:
            values = [("host_perf_counter", "cpu", "host", span["seconds"])]
            if "last" in span:
                ready = span["last"].query()
                seconds = span["first"].elapsed_time(span["last"]) / 1000 if ready else None
                values.append(("cuda_event", self.device, span["stream"], seconds))
            for method, device, stream, seconds in values:
                key = (span["category"], span["subtype"], span["role"], method, device, stream)
                row = grouped.setdefault(key, {"seconds": 0.0, "sample_count": 0, "missing_samples": 0})
                if seconds is None:
                    row["missing_samples"] += 1
                else:
                    row["seconds"] += seconds
                    row["sample_count"] += 1
        for i, ((category, subtype, role, method, device, stream), values) in enumerate(grouped.items()):
            self.records.append(
                {
                    "record_id": f"{self.scope}:{self.boundary}:{i}",
                    "scope": self.scope,
                    "worker_id": self.worker_id,
                    "stage": self.stage,
                    "category": category,
                    "subtype": subtype,
                    "aggregation_role": role,
                    "method": method,
                    "device": device,
                    "stream": stream,
                    "partial": bool(partial or values["missing_samples"]),
                    **values,
                    "seconds": values["seconds"] if values["sample_count"] else None,
                    "missing_reason": "cuda_events_pending_at_boundary" if values["missing_samples"] else None,
                }
            )
        self.pending.clear()
        self.boundary += 1

    def close(self, partial):
        self.boundary_flush(partial)
        frame = {
            "schema_version": SCHEMA,
            "profile": self.spec,
            "run_id": self.spec["run_id"],
            "system": self.spec["system"],
            "scope": self.scope,
            "worker_id": self.worker_id,
            "pid": os.getpid(),
            "device_visibility": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "stream_coverage": "current stream only; process-local device ordinal; join PID to resource sidecar",
            "stage": self.stage,
            "context": self.context,
            "clock_id": self.clock_id,
            "started_monotonic_ns": self.start,
            "ended_monotonic_ns": time.monotonic_ns(),
            "partial": bool(partial),
            "records": self.records,
            "legacy_native_stats": self.native_stats,
            "legacy_stats_note": "raw diagnostics only; may contain exposure counters and derived residuals; never sum as seconds",
        }
        directory = Path(self.spec["directory"])
        directory.mkdir(parents=True, exist_ok=True)
        host = hashlib.sha256(socket.gethostname().encode()).hexdigest()[:12]
        path = directory / f"{host}-{os.getpid()}-{threading.get_ident()}-{self.worker_id}.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(frame, allow_nan=False, sort_keys=True) + "\n")


def call(category, subtype, function, *args, cuda=True, **kwargs):
    profile = _CURRENT.get()
    if profile is None:
        return function(*args, **kwargs)
    return profile.call(category, subtype, function, *args, cuda=cuda, **kwargs)


def driver_call(config, subtype, function, *args, **kwargs):
    if config.get("native_timing_profile") is None:
        return function(*args, **kwargs)
    from types import SimpleNamespace

    @scope("finalize", driver=True)
    def invoke(owner):
        return call("ORCH", subtype, function, *args, cuda=False, **kwargs)

    return invoke(SimpleNamespace(config=config))


def timed(category, subtype, *, cuda=False):

    def decorate(function):

        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            return call(category, subtype, function, *args, cuda=cuda, **kwargs)

        return wrapped

    return decorate


def batches(iterable):
    if _CURRENT.get() is None:
        yield from iterable
        return
    iterator = call("DATA", "loader_iter", iter, iterable, cuda=False)
    while True:
        try:
            batch = call("DATA", "loader_next", next, iterator, cuda=False)
        except StopIteration:
            return
        yield batch


def boundary():
    profile = _CURRENT.get()
    if profile is not None:
        profile.boundary_flush()


def scope(subtype, *, config_attr="config", driver=False):

    def decorate(function):
        signature = inspect.signature(function)

        @functools.wraps(function)
        def wrapped(self, *args, **kwargs):
            from baselines.native.core import timing_profile as runtime

            config = getattr(self, config_attr, {})
            spec = config.get("native_timing_profile") if isinstance(config, dict) else None
            worker = None if driver else getattr(self, "worker_id", None)
            active = runtime._CURRENT.get()
            if spec is None:
                if active is None:
                    return function(self, *args, **kwargs)
                disabled_token = runtime._CURRENT.set(None)
                try:
                    return function(self, *args, **kwargs)
                finally:
                    runtime._CURRENT.reset(disabled_token)
            if active is not None and active.worker_id == worker and (active.spec == spec):
                return function(self, *args, **kwargs)
            bound = signature.bind(self, *args, **kwargs).arguments
            context = (
                bound.get("counting_context")
                or bound.get("sampling_context")
                or bound.get("instance_id")
                or getattr(self, "instance_id", None)
            )
            stage = context.get("phase", "search") if isinstance(context, dict) else "search"
            if subtype in {"setup", "candidate_setup"}:
                stage = "setup"
            elif subtype == "finalize":
                stage = "finalize"
            profile = runtime.Profile(
                spec,
                worker_id=None if driver else int(self.worker_id),
                device="cpu" if driver else self.device,
                stage=stage,
                context=context,
            )
            token = runtime._CURRENT.set(profile)
            error = None
            try:
                category = "SETUP" if stage == "setup" else "EVAL" if subtype == "native_score" else None
                result = profile.call(category, subtype, function, self, *args, cuda=False, **kwargs)
                if isinstance(result, tuple) and result and isinstance(result[-1], dict):
                    profile.native_stats = result[-1]
                elif isinstance(result, dict) and isinstance(result.get("timing"), dict):
                    profile.native_stats = result["timing"]
                return result
            except BaseException as exc:
                error = exc
                raise
            finally:
                try:
                    profile.close(error is not None)
                except Exception as failure:
                    if error is None:
                        raise
                    error.add_note(f"native profiling close failed: {failure}")
                finally:
                    runtime._CURRENT.reset(token)

        return wrapped

    return decorate
