from __future__ import annotations
from typing import Any, Dict, Iterable, List, Mapping, Optional

LEDGER_SCHEMA = "fastgnas_instance_ledger_0927a_v1"
RECONCILIATION_SCHEMA = "fastgnas_instance_reconciliation_0927a_v1"
PHASES = ("warmup", "search")
NUMERICAL_FAILURE_KIND = "candidate_numerical_failure"
_CONTEXT_KEYS = ("run_id", "phase", "candidate_instance_id", "segment_id")
NUMERICAL_FAILURE_PROTOCOL_V1 = "numerical_failure_v1"
NUMERICAL_FAILURE_PROTOCOLS = (NUMERICAL_FAILURE_PROTOCOL_V1,)
NON_FINITE_LOSS = "non_finite_loss"
NON_FINITE_STATE = "non_finite_state"
NON_FINITE_LOGITS = "non_finite_logits"
NUMERICAL_FAILURE_KINDS = (NON_FINITE_LOSS, NON_FINITE_STATE, NON_FINITE_LOGITS)


def parse_numerical_failure_protocol(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or value not in NUMERICAL_FAILURE_PROTOCOLS:
        raise ValueError(
            f"numerical_failure_protocol 必须为 None 或 {NUMERICAL_FAILURE_PROTOCOLS} 之一，得到 {value!r}"
        )
    return value


def _nonneg_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def failure_envelope_problems(envelope: Any, *, name: str = "?") -> List[str]:
    import math

    if not isinstance(envelope, Mapping):
        return [f"候选 {name} 数值失败缺少 numerical_failure 载体"]
    problems: List[str] = []
    if envelope.get("numerical_failure_protocol") != NUMERICAL_FAILURE_PROTOCOL_V1:
        problems.append(f"候选 {name} 失败载体协议不符: {envelope.get('numerical_failure_protocol')!r}")
    if envelope.get("kind") not in NUMERICAL_FAILURE_KINDS:
        problems.append(f"候选 {name} 失败类型未知: {envelope.get('kind')!r}")
    workers = envelope.get("worker_ids")
    if not isinstance(workers, list) or not workers or (not all((_nonneg_int(w) for w in workers))):
        problems.append(f"候选 {name} 失败载体 worker_ids 缺失或非法: {workers!r}")
    if not isinstance(envelope.get("location"), str) or not envelope.get("location"):
        problems.append(f"候选 {name} 失败载体缺少 location")
    for key in ("completed_batches", "seed_exposures"):
        if not _nonneg_int(envelope.get(key)):
            problems.append(f"候选 {name} 失败载体 {key} 缺失或非法（实际工作量不完整）: {envelope.get(key)!r}")
    elapsed = envelope.get("elapsed_seconds")
    if elapsed is not None and (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or (not math.isfinite(float(elapsed)))
        or (float(elapsed) < 0)
    ):
        problems.append(f"候选 {name} 失败载体 elapsed_seconds 非法: {elapsed!r}")
    return problems


class CandidateNumericalFailure(RuntimeError):
    swiftgnas_failure_kind = NUMERICAL_FAILURE_KIND

    def __init__(self, message: str, *, detail: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.detail = dict(detail or {})

    def __reduce__(self):
        return (_rebuild_numerical_failure, (str(self), self.detail))


def _rebuild_numerical_failure(message: str, detail: Dict[str, Any]) -> "CandidateNumericalFailure":
    return CandidateNumericalFailure(message, detail=detail)


def numerical_failure_detail(exc: BaseException) -> Optional[Dict[str, Any]]:
    seen = set()
    stack: List[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if (
            isinstance(current, CandidateNumericalFailure)
            or getattr(type(current), "swiftgnas_failure_kind", None) == NUMERICAL_FAILURE_KIND
        ):
            detail = getattr(current, "detail", None)
            return dict(detail) if isinstance(detail, dict) else {"message": str(current)}
        for attr in ("cause", "__cause__"):
            nxt = getattr(current, attr, None)
            if isinstance(nxt, BaseException):
                stack.append(nxt)
    return None


def validate_counting_context(context: Optional[Mapping[str, Any]]) -> Optional[Dict[str, str]]:
    if context is None:
        return None
    if not isinstance(context, Mapping):
        raise ValueError(f"counting_context 必须是 mapping，得到 {type(context).__name__}")
    extra = set(context) - set(_CONTEXT_KEYS)
    if extra:
        raise ValueError(f"counting_context 含未知键: {sorted(extra)}")
    normalized: Dict[str, str] = {}
    for key in _CONTEXT_KEYS:
        value = context.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"counting_context.{key} 必须是非空字符串，得到 {value!r}")
        normalized[key] = value
    if normalized["phase"] not in PHASES:
        raise ValueError(f"counting_context.phase 必须是 {PHASES} 之一，得到 {normalized['phase']!r}")
    return normalized


class WorkerInstanceLedger:
    def __init__(self, worker_id: int):
        self.worker_id = int(worker_id)
        self._entries: Dict[tuple, Dict[str, Any]] = {}
        self._unattributed = {"effective_batches": 0, "seed_exposures": 0, "calls": 0}
        self._segments_seen: set = set()

    def begin_segment(self, context: Optional[Dict[str, str]], spec_digest: str) -> Optional[Dict[str, Any]]:
        if context is None:
            self._unattributed["calls"] += 1
            return None
        key = (context["run_id"], context["phase"], context["candidate_instance_id"])
        seg_key = key + (context["segment_id"],)
        if seg_key in self._segments_seen:
            raise ValueError(f"segment_id 重复（重试必须使用新 segment_id）: {seg_key}")
        entry = self._entries.get(key)
        if entry is None:
            entry = {
                "run_id": key[0],
                "phase": key[1],
                "candidate_instance_id": key[2],
                "worker_id": self.worker_id,
                "arch_spec_digest": spec_digest,
                "effective_batches": 0,
                "seed_exposures": 0,
                "segments": [],
            }
            self._entries[key] = entry
        elif entry["arch_spec_digest"] != spec_digest:
            raise ValueError(
                f"同一候选实例出现不同 spec: {key}（已登记 {entry['arch_spec_digest'][:12]}，本次 {spec_digest[:12]}）"
            )
        self._segments_seen.add(seg_key)
        segment = {
            "segment_id": context["segment_id"],
            "effective_batches": 0,
            "seed_exposures": 0,
            "status": "running",
        }
        entry["segments"].append(segment)
        return segment

    def record_update(self, segment: Optional[Dict[str, Any]], seed_count: int) -> None:
        seed_count = int(seed_count)
        if seed_count < 0:
            raise ValueError(f"seed_count 不能为负: {seed_count}")
        if segment is None:
            self._unattributed["effective_batches"] += 1
            self._unattributed["seed_exposures"] += seed_count
            return
        segment["effective_batches"] += 1
        segment["seed_exposures"] += seed_count
        entry = self._entry_for_segment(segment)
        entry["effective_batches"] += 1
        entry["seed_exposures"] += seed_count

    def finish_segment(self, segment: Optional[Dict[str, Any]], status: str, detail: Optional[Dict] = None) -> None:
        if segment is None:
            return
        segment["status"] = status
        if detail:
            segment["failure"] = dict(detail)

    def _entry_for_segment(self, segment: Dict[str, Any]) -> Dict[str, Any]:
        for entry in self._entries.values():
            if any((s is segment for s in entry["segments"])):
                return entry
        raise KeyError("segment 未登记")

    def snapshot(self) -> Dict[str, Any]:
        import copy

        return {
            "schema": LEDGER_SCHEMA,
            "worker_id": self.worker_id,
            "entries": [copy.deepcopy(e) for e in self._entries.values()],
            "unattributed": dict(self._unattributed),
        }


def aggregate_instance_ledgers(snapshots: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    seen_workers = set()
    instances: Dict[tuple, Dict[str, Any]] = {}
    unattributed = {"effective_batches": 0, "seed_exposures": 0, "calls": 0}
    for snap in snapshots:
        if snap.get("schema") != LEDGER_SCHEMA:
            raise ValueError(f"未知实例账本 schema: {snap.get('schema')!r}")
        worker_id = int(snap["worker_id"])
        if worker_id in seen_workers:
            raise ValueError(f"worker {worker_id} 的账本快照重复出现（重复导出不得重复累计）")
        seen_workers.add(worker_id)
        for key in unattributed:
            unattributed[key] += int(snap.get("unattributed", {}).get(key, 0))
        for entry in snap.get("entries", []):
            if int(entry["worker_id"]) != worker_id:
                raise ValueError(f"账本条目 worker_id 与快照不一致: {entry['worker_id']} vs {worker_id}")
            key = (entry["run_id"], entry["phase"], entry["candidate_instance_id"])
            slot = instances.setdefault(
                key,
                {
                    "run_id": key[0],
                    "phase": key[1],
                    "candidate_instance_id": key[2],
                    "arch_spec_digest": entry["arch_spec_digest"],
                    "effective_batches": 0,
                    "seed_exposures": 0,
                    "segment_count": 0,
                    "per_worker": {},
                    "spec_conflict": False,
                },
            )
            if slot["arch_spec_digest"] != entry["arch_spec_digest"]:
                slot["spec_conflict"] = True
            slot["effective_batches"] += int(entry["effective_batches"])
            slot["seed_exposures"] += int(entry["seed_exposures"])
            slot["segment_count"] += len(entry.get("segments", []))
            slot["per_worker"][str(worker_id)] = {
                "effective_batches": int(entry["effective_batches"]),
                "seed_exposures": int(entry["seed_exposures"]),
                "segments": entry.get("segments", []),
            }
    return {
        "schema": LEDGER_SCHEMA,
        "workers": sorted(seen_workers),
        "instances": list(instances.values()),
        "unattributed": unattributed,
    }


def _sum_totals(snapshots: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    out = {"effective_batches": 0, "seed_exposures": 0}
    for snap in snapshots:
        for key in out:
            out[key] += int(snap[key])
    return out


def reconcile_instance_ledger(
    aggregate: Mapping[str, Any],
    *,
    run_id: str,
    expected_search_instances: Mapping[str, str],
    warmup_total_snapshots: List[Mapping[str, Any]],
    final_total_snapshots: List[Mapping[str, Any]],
    failed_instances: Optional[Mapping[str, Any]] = None,
    unknown_workers: Iterable[int] = (),
) -> Dict[str, Any]:
    failures: List[str] = []
    failed_instances = dict(failed_instances or {})
    unknown_workers = sorted(set((int(w) for w in unknown_workers)))
    if len(warmup_total_snapshots) != len(final_total_snapshots):
        failures.append("warmup/final 总账快照 worker 数不一致")
    per_worker_diff = []
    for idx, (warm, final) in enumerate(zip(warmup_total_snapshots, final_total_snapshots)):
        diff = {k: int(final[k]) - int(warm[k]) for k in ("effective_batches", "seed_exposures")}
        if any((v < 0 for v in diff.values())):
            failures.append(f"worker {idx} 总账差分为负: {diff}")
        per_worker_diff.append(diff)
    search_totals = {k: sum((d[k] for d in per_worker_diff)) for k in ("effective_batches", "seed_exposures")}
    warmup_totals = _sum_totals(warmup_total_snapshots)
    sums = {phase: {"effective_batches": 0, "seed_exposures": 0} for phase in PHASES}
    by_search_id: Dict[str, Dict[str, Any]] = {}
    for inst in aggregate.get("instances", []):
        if inst["run_id"] != run_id:
            failures.append(f"账本含其他 run 的条目: {inst['run_id']!r}/{inst['candidate_instance_id']!r}")
            continue
        if inst.get("spec_conflict"):
            failures.append(f"实例跨 worker spec 冲突: {inst['candidate_instance_id']}")
        for key in ("effective_batches", "seed_exposures"):
            sums[inst["phase"]][key] += int(inst[key])
        if inst["phase"] == "search":
            by_search_id[inst["candidate_instance_id"]] = inst
    unattributed = aggregate.get("unattributed", {})
    if int(unattributed.get("effective_batches", 0)) or int(unattributed.get("seed_exposures", 0)):
        failures.append(f"存在未归属训练计数（调用未携带 counting_context）: {unattributed}")
    unknown_ids = sorted(set(by_search_id) - set(expected_search_instances))
    if unknown_ids:
        failures.append(f"账本含未提案的搜索实例 ID: {unknown_ids}")
    for inst_id, digest in expected_search_instances.items():
        inst = by_search_id.get(inst_id)
        if inst is None:
            if inst_id in failed_instances:
                continue
            failures.append(f"提案实例缺少训练计数: {inst_id}")
            continue
        if inst["arch_spec_digest"] != digest:
            failures.append(f"同 ID 不同 spec: {inst_id}")
    if sums["search"] != search_totals:
        failures.append(f"搜索实例明细之和 {sums['search']} != 总账差分 {search_totals}")
    if sums["warmup"] != warmup_totals:
        failures.append(f"预热实例明细之和 {sums['warmup']} != 预热快照总账 {warmup_totals}")
    if unknown_workers:
        status = "incomplete"
    elif failures:
        status = "failed"
    else:
        status = "reconciled"
    return {
        "schema": RECONCILIATION_SCHEMA,
        "status": status,
        "failures": failures,
        "unknown_workers": unknown_workers,
        "search_totals_from_monotonic_counters": search_totals,
        "warmup_totals_from_monotonic_counters": warmup_totals,
        "instance_sums": sums,
        "per_worker_search_diff": per_worker_diff,
    }
