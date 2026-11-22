from __future__ import annotations
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch

REFRESH_REQUEST_PROTOCOL = "candidate_epoch_v1"


@dataclass(frozen=True)
class SnapshotMeta:
    candidate_instance: str
    epoch: int
    source_worker: int
    source_step: int
    generation: int
    schema_digest: str
    terminal: bool

    def key(self) -> Tuple[str, int]:
        return (self.candidate_instance, self.epoch)


@dataclass(frozen=True)
class SnapshotVersion:
    meta: SnapshotMeta
    target: int
    revision: int


@dataclass(frozen=True)
class SnapshotUnchanged:
    version: SnapshotVersion


@dataclass
class H1Snapshot:
    meta: SnapshotMeta
    global_ids: torch.Tensor
    h1: torch.Tensor
    publish_submitted_at: Optional[float] = None
    mailbox_received_at: Optional[float] = None
    delivery_version: Optional[SnapshotVersion] = None

    def size_nodes(self) -> int:
        return int(self.global_ids.numel())


@dataclass(frozen=True)
class DoneReceipt:
    candidate_instance: str
    epoch: int
    generation: int
    source_step: int


@dataclass
class MailboxEvent:
    kind: str
    source: int
    target: int
    instance: str
    epoch: int
    generation: int
    at: float
    detail: str = ""


class MailboxTimeout(RuntimeError):
    pass


class MailboxClient:
    def begin_context(self, candidate_instance: str) -> None: ...

    def active_context(self) -> Optional[str]: ...

    def publish(self, source: int, target: int, snapshot: H1Snapshot) -> None: ...

    def latest(self, target: int, source: int, candidate_instance: str, epoch: int) -> Optional[H1Snapshot]: ...

    def latest_if_changed(self, target, source, candidate_instance, epoch, validated_version=None): ...

    def delivery_stats(self): ...

    def set_progress(self, source: int, step: int, candidate_instance: str = "") -> None: ...

    def progress_map(self) -> Dict[int, int]: ...

    def request_refresh(
        self, target: int, source: int, candidate_instance: str = "", epoch: Optional[int] = None
    ) -> None: ...

    def set_wait_deadline(self, deadline: float | None) -> None: ...

    def take_requests(
        self, source: int, candidate_instance: Optional[str] = None, epoch: Optional[int] = None
    ) -> List[int]: ...

    def mark_done(self, source: int, receipt: DoneReceipt) -> None: ...

    def done_map(self) -> Dict[int, DoneReceipt]: ...

    def signal_cancel(self, reason: str) -> None: ...

    def cancel_reason(self) -> Optional[str]: ...

    def clear_cancel(self, reason: str) -> None: ...

    def events(self) -> List[MailboxEvent]: ...


class _MailboxState:
    def __init__(self, clock=None, *, conditional=False):
        self.conditional = bool(conditional)
        self._revision = 0
        self._delivery = dict(queries=0, unchanged=0, full=0, conditional_full=0, logical_payload_bytes=0)
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._context: Optional[str] = None
        self._latest: Dict[Tuple[int, int], H1Snapshot] = {}
        self._progress: Dict[int, int] = {}
        self._requests: Dict[int, set] = {}
        self._epoch_requests: Dict[Tuple[int, str, int], set] = {}
        self._request_epochs: Dict[Tuple[int, str], int] = {}
        self._done: Dict[int, DoneReceipt] = {}
        self._cancel: Optional[str] = None
        self._events: List[MailboxEvent] = []

    def now(self) -> float:
        return float(self._clock())

    def _log(self, kind, source, target, instance, epoch, generation, detail=""):
        self._events.append(MailboxEvent(kind, source, target, instance, epoch, generation, self.now(), detail))

    def begin_context(self, candidate_instance: str) -> None:
        with self._lock:
            self._context = str(candidate_instance)
            self._latest.clear()
            self._progress.clear()
            self._requests.clear()
            self._epoch_requests.clear()
            self._request_epochs.clear()
            self._done.clear()
            self._log("context", -1, -1, self._context, -1, -1)

    def active_context(self) -> Optional[str]:
        with self._lock:
            return self._context

    def publish(self, source: int, target: int, snapshot: H1Snapshot) -> None:
        with self._lock:
            now = self.now()
            snapshot.mailbox_received_at = now
            key = (int(source), int(target))
            meta = snapshot.meta
            if self._context is not None and meta.candidate_instance != self._context:
                self._log(
                    "publish_rejected",
                    int(source),
                    int(target),
                    meta.candidate_instance,
                    meta.epoch,
                    meta.generation,
                    "stale-instance",
                )
                return
            current = self._latest.get(key)
            if current is not None:
                same_instance = current.meta.candidate_instance == meta.candidate_instance
                if not same_instance or int(meta.epoch) < int(current.meta.epoch):
                    self._log(
                        "publish_rejected",
                        int(source),
                        int(target),
                        meta.candidate_instance,
                        meta.epoch,
                        meta.generation,
                        f"older-identity-than-{current.meta.candidate_instance}@{current.meta.epoch}",
                    )
                    return
                if same_instance and int(meta.epoch) > int(current.meta.epoch):
                    pass
                elif meta.generation <= current.meta.generation:
                    self._log(
                        "publish_rejected",
                        int(source),
                        int(target),
                        meta.candidate_instance,
                        meta.epoch,
                        meta.generation,
                        f"stale-generation-{meta.generation}<={current.meta.generation}",
                    )
                    return
            self._advance_request_epoch(int(source), meta.candidate_instance, int(meta.epoch))
            if self.conditional:
                self._revision += 1
                snapshot = self._copy_snapshot(snapshot)
                snapshot.delivery_version = SnapshotVersion(meta, int(target), self._revision)
            self._latest[key] = snapshot
            self._log("publish", int(source), int(target), meta.candidate_instance, meta.epoch, meta.generation)

    def latest(self, target: int, source: int, candidate_instance: str, epoch: int) -> Optional[H1Snapshot]:
        with self._lock:
            if self.conditional:
                return self._deliver(target, source, candidate_instance, epoch)
            snap = self._latest.get((int(source), int(target)))
            if snap is None or snap.meta.key() != (candidate_instance, int(epoch)):
                return None
            self._log("pull", int(source), int(target), candidate_instance, int(epoch), snap.meta.generation)
            return snap

    @staticmethod
    def _copy_snapshot(snapshot):
        return H1Snapshot(
            snapshot.meta,
            snapshot.global_ids.detach().cpu().clone(),
            snapshot.h1.detach().cpu().clone(),
            snapshot.publish_submitted_at,
            snapshot.mailbox_received_at,
            snapshot.delivery_version,
        )

    def _deliver(self, target, source, candidate_instance, epoch, validated_version=None, *, conditional=False):
        self._delivery["queries"] += 1
        snap = self._latest.get((int(source), int(target)))
        if snap is None or snap.meta.key() != (candidate_instance, int(epoch)):
            return None
        self._log("pull", int(source), int(target), candidate_instance, int(epoch), snap.meta.generation)
        version = snap.delivery_version
        if conditional and version is not None and (validated_version is not None) and (version == validated_version):
            self._delivery["unchanged"] += 1
            return SnapshotUnchanged(version)
        self._delivery["full"] += 1
        self._delivery["conditional_full"] += int(conditional)
        self._delivery["logical_payload_bytes"] += (
            snap.global_ids.numel() * snap.global_ids.element_size() + snap.h1.numel() * snap.h1.element_size()
        )
        return self._copy_snapshot(snap) if self.conditional else snap

    def latest_if_changed(self, target, source, candidate_instance, epoch, validated_version=None):
        if not self.conditional:
            raise ValueError("conditional delivery requires immutable mailbox mode")
        with self._lock:
            return self._deliver(target, source, candidate_instance, epoch, validated_version, conditional=True)

    def delivery_stats(self):
        with self._lock:
            return {
                **self._delivery,
                "scope": "mailbox_lifetime_v1",
                "payload_byte_semantics": "logical_tensor_bytes_not_network",
            }

    def set_progress(self, source: int, step: int, candidate_instance: str = "") -> None:
        with self._lock:
            if self._context is not None and candidate_instance and (candidate_instance != self._context):
                self._log("publish_rejected", int(source), -1, candidate_instance, -1, -1, "stale-instance-progress")
                return
            self._progress[int(source)] = int(step)
            self._log("progress", int(source), -1, self._context or "", -1, -1, f"step={step}")

    def progress_map(self) -> Dict[int, int]:
        with self._lock:
            return dict(self._progress)

    @staticmethod
    def _validate_request_scope(candidate_instance, epoch):
        if not isinstance(candidate_instance, str) or not candidate_instance:
            raise ValueError("epoch-scoped requests require a nonempty candidate identity")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("request epoch must be a nonnegative integer")

    def _advance_request_epoch(self, source, candidate_instance, epoch):
        owner = (source, candidate_instance)
        if epoch > self._request_epochs.get(owner, -1):
            self._request_epochs[owner] = epoch
            expired = [key for key in self._epoch_requests if key[:2] == owner and key[2] < epoch]
            for key in expired:
                self._epoch_requests.pop(key)

    def request_refresh(
        self, target: int, source: int, candidate_instance: str = "", epoch: Optional[int] = None
    ) -> None:
        if epoch is not None:
            self._validate_request_scope(candidate_instance, epoch)
        with self._lock:
            if self._context is not None and candidate_instance and (candidate_instance != self._context):
                self._log(
                    "publish_rejected",
                    int(source),
                    int(target),
                    candidate_instance,
                    epoch if epoch is not None else -1,
                    -1,
                    "stale-instance-request",
                )
                return
            if epoch is None:
                self._requests.setdefault(int(source), set()).add(int(target))
                self._log("request", int(source), int(target), self._context or "", -1, -1)
                return
            owner = (int(source), candidate_instance)
            if epoch < self._request_epochs.get(owner, -1):
                self._log(
                    "request_rejected", int(source), int(target), candidate_instance, epoch, -1, "stale-epoch-request"
                )
                return
            self._epoch_requests.setdefault((*owner, epoch), set()).add(int(target))
            self._log("request", int(source), int(target), candidate_instance, epoch, -1)

    def take_requests(
        self, source: int, candidate_instance: Optional[str] = None, epoch: Optional[int] = None
    ) -> List[int]:
        if epoch is not None or candidate_instance is not None:
            self._validate_request_scope(candidate_instance, epoch)
        with self._lock:
            if epoch is None:
                return sorted(self._requests.pop(int(source), set()))
            if self._context is not None and candidate_instance != self._context:
                return []
            owner = (int(source), candidate_instance)
            if epoch < self._request_epochs.get(owner, -1):
                return []
            self._advance_request_epoch(*owner, epoch)
            return sorted(self._epoch_requests.pop((*owner, epoch), set()))

    def mark_done(self, source: int, receipt: DoneReceipt) -> None:
        with self._lock:
            if self._context is not None and receipt.candidate_instance != self._context:
                self._log(
                    "publish_rejected",
                    int(source),
                    -1,
                    receipt.candidate_instance,
                    receipt.epoch,
                    receipt.generation,
                    "stale-instance-done",
                )
                return
            current = self._done.get(int(source))
            if current is not None and current.candidate_instance == receipt.candidate_instance:
                if (int(receipt.epoch), int(receipt.generation)) <= (int(current.epoch), int(current.generation)):
                    self._log(
                        "publish_rejected",
                        int(source),
                        -1,
                        receipt.candidate_instance,
                        receipt.epoch,
                        receipt.generation,
                        f"stale-done-{receipt.epoch}/{receipt.generation}",
                    )
                    return
            self._done[int(source)] = receipt
            self._log("done", int(source), -1, receipt.candidate_instance, receipt.epoch, receipt.generation)

    def done_map(self) -> Dict[int, DoneReceipt]:
        with self._lock:
            return dict(self._done)

    def signal_cancel(self, reason: str) -> None:
        with self._lock:
            if self._cancel is None:
                self._cancel = str(reason)
                self._log("cancel", -1, -1, self._context or "", -1, -1, reason)

    def cancel_reason(self) -> Optional[str]:
        with self._lock:
            return self._cancel

    def clear_cancel(self, reason: str) -> None:
        with self._lock:
            if self._cancel is not None:
                self._log("cancel_cleared", -1, -1, self._context or "", -1, -1, f"{reason} | was: {self._cancel}")
            self._cancel = None

    def events(self) -> List[MailboxEvent]:
        with self._lock:
            return list(self._events)


class InProcessMailbox(MailboxClient):
    def __init__(self, clock=None, *, conditional=False):
        self._state = _MailboxState(clock=clock, conditional=conditional)

    def begin_context(self, candidate_instance: str) -> None:
        self._state.begin_context(candidate_instance)

    def active_context(self) -> Optional[str]:
        return self._state.active_context()

    def publish(self, source: int, target: int, snapshot: H1Snapshot) -> None:
        self._state.publish(source, target, snapshot)

    def latest(self, target: int, source: int, candidate_instance: str, epoch: int) -> Optional[H1Snapshot]:
        return self._state.latest(target, source, candidate_instance, epoch)

    def latest_if_changed(self, target, source, candidate_instance, epoch, validated_version=None):
        return self._state.latest_if_changed(target, source, candidate_instance, epoch, validated_version)

    def delivery_stats(self):
        return self._state.delivery_stats()

    def set_progress(self, source: int, step: int, candidate_instance: str = "") -> None:
        self._state.set_progress(source, step, candidate_instance)

    def progress_map(self) -> Dict[int, int]:
        return self._state.progress_map()

    def request_refresh(
        self, target: int, source: int, candidate_instance: str = "", epoch: Optional[int] = None
    ) -> None:
        self._state.request_refresh(target, source, candidate_instance, epoch)

    def set_wait_deadline(self, deadline) -> None:
        return None

    def take_requests(
        self, source: int, candidate_instance: Optional[str] = None, epoch: Optional[int] = None
    ) -> List[int]:
        return self._state.take_requests(source, candidate_instance, epoch)

    def mark_done(self, source: int, receipt: DoneReceipt) -> None:
        self._state.mark_done(source, receipt)

    def done_map(self) -> Dict[int, DoneReceipt]:
        return self._state.done_map()

    def signal_cancel(self, reason: str) -> None:
        self._state.signal_cancel(reason)

    def cancel_reason(self) -> Optional[str]:
        return self._state.cancel_reason()

    def clear_cancel(self, reason: str) -> None:
        self._state.clear_cancel(reason)

    def events(self) -> List[MailboxEvent]:
        return self._state.events()


def build_snapshot_meta(
    candidate_instance: str,
    epoch: int,
    source_worker: int,
    source_step: int,
    generation: int,
    schema_digest: str,
    terminal: bool,
) -> SnapshotMeta:
    return SnapshotMeta(
        candidate_instance,
        int(epoch),
        int(source_worker),
        int(source_step),
        int(generation),
        schema_digest,
        bool(terminal),
    )


class RayMailboxClient(MailboxClient):
    def __init__(self, handle, *, rpc_timeout: float = 60.0):
        self.handle = handle
        self.rpc_timeout = float(rpc_timeout)
        self.rpc_deadline = None

    def publish(self, source: int, target: int, snapshot: H1Snapshot) -> None:
        snapshot.publish_submitted_at = time.time()
        self.handle.publish.remote(int(source), int(target), snapshot)

    def _get(self, ref):
        timeout = self.rpc_timeout
        if self.rpc_deadline is not None:
            remaining = self.rpc_deadline - time.time()
            if remaining <= 0.05:
                raise MailboxTimeout(f"mailbox RPC 剩余预算耗尽（deadline={self.rpc_deadline:.3f}）")
            timeout = min(timeout, remaining)
        import ray

        try:
            return ray.get(ref, timeout=timeout)
        except ray.exceptions.GetTimeoutError as exc:
            raise MailboxTimeout(f"mailbox RPC 超时（{timeout:.3f}s）") from exc

    def begin_context(self, candidate_instance: str) -> None:
        self._get(self.handle.begin_context.remote(str(candidate_instance)))

    def active_context(self) -> Optional[str]:
        return self._get(self.handle.active_context.remote())

    def latest(self, target: int, source: int, candidate_instance: str, epoch: int) -> Optional[H1Snapshot]:
        return self._get(self.handle.latest.remote(int(target), int(source), candidate_instance, int(epoch)))

    def latest_if_changed(self, target, source, candidate_instance, epoch, validated_version=None):
        return self._get(
            self.handle.latest_if_changed.remote(
                int(target), int(source), candidate_instance, int(epoch), validated_version
            )
        )

    def delivery_stats(self):
        return self._get(self.handle.delivery_stats.remote())

    def set_progress(self, source: int, step: int, candidate_instance: str = "") -> None:
        self.handle.set_progress.remote(int(source), int(step), str(candidate_instance))

    def progress_map(self) -> Dict[int, int]:
        return self._get(self.handle.progress_map.remote())

    def request_refresh(
        self, target: int, source: int, candidate_instance: str = "", epoch: Optional[int] = None
    ) -> None:
        if epoch is None:
            self.handle.request_refresh.remote(int(target), int(source), str(candidate_instance))
        else:
            _MailboxState._validate_request_scope(candidate_instance, epoch)
            self.handle.request_refresh.remote(int(target), int(source), candidate_instance, epoch)

    def set_wait_deadline(self, deadline) -> None:
        self.rpc_deadline = float(deadline) if deadline is not None else None

    def take_requests(
        self, source: int, candidate_instance: Optional[str] = None, epoch: Optional[int] = None
    ) -> List[int]:
        if epoch is None and candidate_instance is None:
            return self._get(self.handle.take_requests.remote(int(source)))
        _MailboxState._validate_request_scope(candidate_instance, epoch)
        return self._get(self.handle.take_requests.remote(int(source), candidate_instance, epoch))

    def mark_done(self, source: int, receipt: DoneReceipt) -> None:
        self.handle.mark_done.remote(int(source), receipt)

    def done_map(self) -> Dict[int, DoneReceipt]:
        return self._get(self.handle.done_map.remote())

    def signal_cancel(self, reason: str) -> None:
        self.handle.signal_cancel.remote(str(reason))

    def cancel_reason(self) -> Optional[str]:
        return self._get(self.handle.cancel_reason.remote())

    def clear_cancel(self, reason: str) -> None:
        self._get(self.handle.clear_cancel.remote(str(reason)))

    def events(self) -> List[MailboxEvent]:
        return self._get(self.handle.events.remote())


_SNAPSHOT_MAILBOX_ACTOR_CLASS = None


def _register_ray_actor():
    import ray

    @ray.remote
    class SnapshotMailboxActor:
        def __init__(self, num_workers: int, conditional=False):
            self._state = _MailboxState(conditional=conditional)
            self.num_workers = int(num_workers)

        def begin_context(self, candidate_instance):
            self._state.begin_context(candidate_instance)

        def active_context(self):
            return self._state.active_context()

        def publish(self, source, target, snapshot):
            self._state.publish(source, target, snapshot)

        def latest(self, target, source, candidate_instance, epoch):
            return self._state.latest(target, source, candidate_instance, epoch)

        def latest_if_changed(self, target, source, candidate_instance, epoch, validated_version=None):
            return self._state.latest_if_changed(target, source, candidate_instance, epoch, validated_version)

        def delivery_stats(self):
            return self._state.delivery_stats()

        def set_progress(self, source, step, candidate_instance=""):
            self._state.set_progress(source, step, candidate_instance)

        def progress_map(self):
            return self._state.progress_map()

        def request_refresh(self, target, source, candidate_instance="", epoch=None):
            self._state.request_refresh(target, source, candidate_instance, epoch)

        def take_requests(self, source, candidate_instance=None, epoch=None):
            return self._state.take_requests(source, candidate_instance, epoch)

        def mark_done(self, source, receipt):
            self._state.mark_done(source, receipt)

        def done_map(self):
            return self._state.done_map()

        def signal_cancel(self, reason):
            self._state.signal_cancel(reason)

        def cancel_reason(self):
            return self._state.cancel_reason()

        def clear_cancel(self, reason):
            self._state.clear_cancel(reason)

        def events(self):
            return self._state.events()

    return SnapshotMailboxActor


def get_snapshot_mailbox_actor_class():
    global _SNAPSHOT_MAILBOX_ACTOR_CLASS
    if _SNAPSHOT_MAILBOX_ACTOR_CLASS is None:
        _SNAPSHOT_MAILBOX_ACTOR_CLASS = _register_ray_actor()
    return _SNAPSHOT_MAILBOX_ACTOR_CLASS


def create_ray_mailbox(num_workers: int, *, conditional=False):
    actor_class = get_snapshot_mailbox_actor_class()
    factory = actor_class.options(name="pipegcn_v2_mailbox")
    handle = factory.remote(num_workers, conditional=True) if conditional else factory.remote(num_workers)
    return (handle, RayMailboxClient(handle))
