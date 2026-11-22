from __future__ import annotations
import sys
import time
from contextvars import ContextVar
from typing import Any

_CURRENT: ContextVar[EpochProfile | None] = ContextVar("swiftgnas_epoch_profile", default=None)


class EpochProfile:
    def __init__(self, *, device, worker_id, scope_id):
        self.device, self.worker_id, self.scope_id = (str(device), worker_id, scope_id)
        self.pending: list[dict[str, Any]] = []
        self.records: list[dict[str, Any]] = []
        self.boundary = 0
        self.stack: list[dict[str, Any]] = []

    def call(self, category, function, *args, _device_events=True, **kwargs):
        span: dict[str, Any] = {"category": category, "aggregation_role": "leaf"}
        if self.stack:
            self.stack[-1]["aggregation_role"] = "parent"
        self.stack.append(span)
        if _device_events and self.device.startswith("cuda"):
            import torch

            stream = torch.cuda.current_stream(self.device)
            first, last = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            first.record(stream)
            span.update(first=first, last=last, stream=str(stream.cuda_stream))
        else:
            span["stream"] = "host"
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            primary = sys.exc_info()[1]
            try:
                span["host_seconds"] = time.perf_counter() - started
                if "last" in span:
                    span["last"].record(stream)
                self.pending.append(span)
            except Exception as error:
                if primary is None:
                    raise
                primary.add_note(f"profiling span finalization also failed: {error}")
            finally:
                self.stack.pop()

    def flush(self, *, partial=False):
        if not self.pending:
            return
        if self.device.startswith("cuda"):
            import torch

            torch.cuda.synchronize(self.device)
        grouped = {}
        for span in self.pending:
            values = [("host_perf_counter", span["host_seconds"])]
            if "first" in span:
                values.append(("cuda_event", span["first"].elapsed_time(span["last"]) / 1000))
            for method, seconds in values:
                key = (span["category"], method, span["stream"], span["aggregation_role"])
                row = grouped.setdefault(key, {"seconds": 0.0, "sample_count": 0})
                row["seconds"] += seconds
                row["sample_count"] += 1
        for index, ((category, method, stream, role), values) in enumerate(grouped.items()):
            self.records.append(
                {
                    "record_id": f"{self.scope_id}:{self.boundary}:{index}",
                    "worker_id": self.worker_id,
                    "category": category,
                    "method": method,
                    "scope": self.scope_id,
                    "device": self.device if method == "cuda_event" else "cpu",
                    "stream": stream if method == "cuda_event" else "host",
                    "task_device": self.device,
                    "aggregation_role": role,
                    "overlap": "host/device nested; workers may overlap",
                    "partial_boundary": partial,
                    **values,
                }
            )
        self.pending.clear()
        self.boundary += 1

    def payload(self):
        return {
            "profile": "sync_breakdown_v1",
            "records": list(self.records),
            "scope_id": self.scope_id,
            "aggregation": "deduplicate shared scopes; never sum host+CUDA as wall",
        }


def profiled_call(category, function, *args, **kwargs):
    profile = _CURRENT.get()
    if profile is None:
        return function(*args, **kwargs)
    return profile.call(category, function, *args, **kwargs)


def profiled_host_call(category, function, *args, **kwargs):
    profile = _CURRENT.get()
    if profile is None:
        return function(*args, **kwargs)
    return profile.call(category, function, *args, _device_events=False, **kwargs)


def profiled_batches(iterable):
    if _CURRENT.get() is None:
        yield from iterable
        return
    iterator = profiled_host_call("DATA_LOADER_ITER", iter, iterable)
    while True:
        try:
            item = profiled_host_call("DATA_LOADER_NEXT", next, iterator)
        except StopIteration:
            return
        yield item


def profile_epoch():
    profile = _CURRENT.get()
    if profile is not None:
        profile.flush()
