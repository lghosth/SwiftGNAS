from __future__ import annotations
import hashlib
import json
import math
import time
from bisect import bisect_right
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import torch
from baselines.native.baseline.pipegcn.backends.pipegcn_worker import (
    PipeGCNWaitTimeout,
    PipeGCNWorkerCancelled,
    PipeGCNWorkerCore,
)
from baselines.native.baseline.pipegcn.components.v2_common_space import (
    CommonSpaceError,
    model_schema_digest,
    validate_arch_spec,
)
from baselines.native.baseline.pipegcn.components.v2_mailbox import (
    REFRESH_REQUEST_PROTOCOL,
    InProcessMailbox,
    MailboxClient,
)
from baselines.native.baseline.pipegcn.components.v2_topology import V2Topology, v2_partition
from baselines.native.core.timing_profile import call as native_call, scope as native_scope
from baselines.native.core.instance_ledger import (
    NON_FINITE_LOGITS,
    NON_FINITE_STATE,
    NUMERICAL_FAILURE_PROTOCOL_V1,
    CandidateNumericalFailure,
    numerical_failure_detail,
    parse_numerical_failure_protocol,
)
from baselines.native.trainer.builder import ModelBuilder
from baselines.native.core.pg_cost_options import validate_cost_options


class PipeGCNBackendError(RuntimeError):
    pass


def _epoch_work_of(exc: BaseException) -> Optional[Dict[str, Any]]:
    seen = set()
    stack = [exc]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        work = getattr(cur, "epoch_work", None)
        if isinstance(work, dict):
            return dict(work)
        for attr in ("cause", "__cause__"):
            nxt = getattr(cur, attr, None)
            if isinstance(nxt, BaseException):
                stack.append(nxt)
    return None


def _is_cancel(exc: BaseException) -> bool:
    seen = set()
    stack = [exc]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, PipeGCNWorkerCancelled):
            return True
        for attr in ("cause", "__cause__"):
            nxt = getattr(cur, attr, None)
            if isinstance(nxt, BaseException):
                stack.append(nxt)
    return False


def aggregate_weighted(states: List[Dict[str, torch.Tensor]], weights: Sequence[float]) -> Dict[str, torch.Tensor]:
    total = float(sum(weights))
    if not states or total <= 0:
        raise PipeGCNBackendError(
            f"曝光加权聚合失败：全部 worker 本 epoch 训练种子曝光为零（weights={list(weights)}），不默用任何 worker 覆盖（0921C §3.3）"
        )
    aggregated: Dict[str, torch.Tensor] = {}
    first = states[0]
    for key, ref in first.items():
        acc = torch.zeros(ref.shape, dtype=torch.float64)
        for weight, state in zip(weights, states):
            acc += float(weight) * state[key].to(torch.float64)
        aggregated[key] = (acc / total).to(ref.dtype)
    return aggregated


def load_graph_receipt(receipt_dir: str | Path) -> Dict[str, Any]:
    receipt_dir = Path(receipt_dir)
    graph_path = receipt_dir / "graph.pt"
    receipt_path = receipt_dir / "data_receipt.json"
    if not graph_path.exists() or not receipt_path.exists():
        raise PipeGCNBackendError(f"图 receipt 缺失: {graph_path} / {receipt_path}")
    payload = torch.load(graph_path, map_location="cpu", weights_only=False)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    for field in ("x", "edge_index", "y", "train_mask", "val_mask"):
        digest = hashlib.sha256(payload[field].numpy().tobytes()).hexdigest()
        expected = receipt["digests"][field]
        if digest != expected:
            raise PipeGCNBackendError(f"图 receipt digest 不匹配: {field} 期望 {expected} 实得 {digest}")
    if int(payload["edge_index"].max().item()) >= int(payload["num_nodes"]):
        raise PipeGCNBackendError("图 receipt edge_index 与 num_nodes 不符")
    return {"graph": payload, "receipt": receipt}


def compute_overlap_receipt(
    mailbox_events: List[dict],
    worker_results: List[dict],
    candidate_instance: str | None = None,
    execution_mode: str = "inprocess-threads",
) -> Dict[str, Any]:

    def _norm_interval(iv):
        return iv if len(iv) == 4 else (iv[0], iv[1], iv[2], None)

    compute_intervals: Dict[int, List[Tuple[int, float, float, str]]] = {}
    consumed: Dict[int, Dict[int, list]] = {}
    for r in worker_results:
        wid = r["worker_id"]
        compute_intervals.setdefault(wid, []).extend(
            (_norm_interval(iv) for iv in r.get("compute_intervals") or r.get("step_intervals", []))
        )
        for source, tuples in (r.get("consumed_generations") or {}).items():
            consumed.setdefault(wid, {}).setdefault(source, []).extend(tuples)
    owner_intervals = {}
    interval_by_worker_step = {}
    for wid, intervals in compute_intervals.items():
        interval_by_worker_step[wid] = {(iv_inst, step): (t0, t1) for step, t0, t1, iv_inst in intervals}
        for _, t0, t1, iv_inst in intervals:
            owner_intervals.setdefault((wid, iv_inst), []).append((t0, t1))
    owner_index = {}
    for key, intervals in owner_intervals.items():
        starts, ends = ([], [])
        maximum = -math.inf
        for start, end in sorted(
            ((a, b) for a, b in intervals if not math.isnan(a) and (not math.isnan(b)) and (a <= b))
        ):
            starts.append(start)
            maximum = max(maximum, end)
            ends.append(maximum)
        owner_index[key] = (starts, ends)
    consumption_by_peer = {}
    for target, peers in consumed.items():
        lookup = interval_by_worker_step.get(target, {})
        for source, rows in peers.items():
            indexed = {}
            for step, gen, epoch, instance in rows:
                key = (gen, epoch, instance)
                maximum, missing, found = indexed.get(key, (-math.inf, False, False))
                interval = lookup.get((instance, step))
                if interval is None:
                    missing = True
                elif not math.isnan(interval[1]):
                    maximum, found = (max(maximum, interval[1]), True)
                indexed[key] = (maximum, missing, found)
            consumption_by_peer[target, source] = indexed
    evidence = []
    overlap_count = 0
    publish_count = 0
    per_candidate: Dict[str, Dict[str, int]] = {}
    for event in mailbox_events:
        if event.get("kind") != "publish":
            continue
        if candidate_instance is not None and event.get("instance") != candidate_instance:
            continue
        publish_count += 1
        inst_key = str(event.get("instance"))
        per_candidate.setdefault(inst_key, {"publish_events": 0, "overlap_evidence_count": 0})
        per_candidate[inst_key]["publish_events"] += 1
        source, target = (event["source"], event["target"])
        epoch, gen = (int(event.get("epoch", -1)), int(event["generation"]))
        tr = float(event["at"])
        instance = event.get("instance")
        starts, ends = owner_index.get((source, instance), ([], []))
        index = bisect_right(starts, tr) - 1
        overlapped = not math.isnan(tr) and index >= 0 and (ends[index] >= tr)
        maximum, missing, found = consumption_by_peer.get((target, source), {}).get(
            (gen, epoch, instance), (-math.inf, False, False)
        )
        consumed_later = found and maximum >= tr or (missing and tr - 1.0 >= tr)
        if overlapped and consumed_later:
            overlap_count += 1
            if len(evidence) < 8:
                evidence.append(
                    {
                        "instance": event.get("instance"),
                        "epoch": epoch,
                        "source": source,
                        "target": target,
                        "generation": gen,
                        "mailbox_received_at": tr,
                        "owner_computing": True,
                    }
                )
            per_candidate.setdefault(str(event.get("instance")), {"publish_events": 0, "overlap_evidence_count": 0})[
                "overlap_evidence_count"
            ] += 1
    return {
        "candidate_instance": candidate_instance,
        "execution_mode": execution_mode,
        "publish_events": publish_count,
        "overlap_evidence_count": overlap_count,
        "real_overlap_present": bool(overlap_count),
        "per_candidate": per_candidate,
        "evidence": evidence[:8],
        "note": "进程内模式仅证明 receipt 逻辑（同步 publish 落在自身计算区间内）；真实通信/计算重叠以 Ray/GPU 运行 receipt 为准",
    }


class PipeGCNBackendV2:
    def __init__(
        self,
        config: Dict[str, Any],
        *,
        graph: Optional[Dict[str, torch.Tensor]] = None,
        graph_receipt_dir: Optional[str] = None,
        use_ray: bool = False,
        clock: Optional[Callable[[], float]] = None,
        sleep_fn: Optional[Callable[[], None]] = None,
        mailbox: Optional[MailboxClient] = None,
    ):
        self.progress = None
        self.config = dict(config)
        self.cost_options = validate_cost_options(config)
        if config.get("feature_storage") == "gpu_resident_v1" and (not use_ray or config.get("device") != "cuda"):
            raise ValueError("gpu_resident_v1 backend requires Ray CUDA workers; driver stays CPU")
        from baselines.native.core.pg_streaming_eval import validate_options

        self.eval_streaming = validate_options(config.get("eval_streaming"))
        self.num_workers = int(config["num_workers"])
        self.device = str(config.get("device", "cpu"))
        self.num_classes = int(config["num_classes"])
        self.steps_per_epoch = config.get("steps_per_epoch")
        self.clock = clock or time.time
        self.use_ray = bool(use_ray)
        self.numerical_failure_protocol = parse_numerical_failure_protocol(config.get("numerical_failure_protocol"))
        if graph is not None:
            self.graph = dict(graph)
            self.graph_receipt = None
        elif graph_receipt_dir is not None:
            loaded = load_graph_receipt(graph_receipt_dir)
            self.graph = loaded["graph"]
            self.graph_receipt = loaded["receipt"]
        else:
            raise PipeGCNBackendError("必须提供 graph 张量或 graph_receipt_dir")
        for field in ("x", "y", "edge_index", "num_nodes"):
            if field not in self.graph:
                raise PipeGCNBackendError(f"graph 缺少字段 {field}")
        train_mask = self.graph.get("train_mask")
        if train_mask is None:
            raise PipeGCNBackendError("graph 缺少 train_mask（v2 训练种子来源）")
        self.train_seed_ids = torch.nonzero(train_mask, as_tuple=False).view(-1)
        self.partition_assignment = v2_partition(int(self.graph["num_nodes"]), self.train_seed_ids, self.num_workers)
        if mailbox is not None:
            self.mailbox = mailbox
        elif self.use_ray:
            from baselines.native.baseline.pipegcn.components.v2_mailbox import create_ray_mailbox

            if config.get("snapshot_delivery") == "conditional_v1":
                _, self.mailbox = create_ray_mailbox(self.num_workers, conditional=True)
            else:
                _, self.mailbox = create_ray_mailbox(self.num_workers)
        else:
            self.mailbox = (
                InProcessMailbox(clock=self.clock, conditional=True)
                if config.get("snapshot_delivery") == "conditional_v1"
                else InProcessMailbox(clock=self.clock)
            )
        self._inprocess_workers: List[PipeGCNWorkerCore] = []
        self._ray_workers: List[Any] = []
        self._active_instance: Optional[str] = None
        self._active_instance_arch: Optional[Dict[str, Any]] = None
        self._active_instance_digest: Optional[str] = None
        self._used_instances: set = set()
        self._threads_sleep = sleep_fn or (lambda: time.sleep(0.005))
        self.setup_seconds = 0.0
        self._cancelled_reason: Optional[str] = None

    @native_scope("setup", driver=True)
    def setup(self) -> Dict[str, Any]:
        t0 = self.clock()
        worker_config = {
            "num_classes": self.num_classes,
            "batch_size": int(self.config["batch_size"]),
            "fan_out": list(self.config["fan_out"]),
            "learning_rate": float(self.config["learning_rate"]),
            "weight_decay": float(self.config["weight_decay"]),
            "hidden_dropout": float(self.config["hidden_dropout"]),
            "eval_batch_size": int(self.config.get("eval_batch_size", self.config["batch_size"])),
            "refresh_interval_steps": int(self.config.get("refresh_interval_steps", 5)),
            "staleness_step_limit": int(self.config.get("staleness_step_limit", 10)),
            "ema_alpha": float(self.config.get("ema_alpha", 0.5)),
            "wait_timeout_seconds": float(self.config.get("wait_timeout_seconds", 120.0)),
            "seed_base": int(self.config.get("seed_base", 3200)),
        }
        worker_config.update(self.cost_options)
        if self.numerical_failure_protocol is not None:
            worker_config["numerical_failure_protocol"] = self.numerical_failure_protocol
        if self.config.get("native_timing_profile") is not None:
            worker_config["native_timing_profile"] = dict(self.config["native_timing_profile"])
        seeds_per_worker = [
            self.train_seed_ids[self.partition_assignment[self.train_seed_ids] == w] for w in range(self.num_workers)
        ]
        if self.use_ray:
            import ray

            actor_cls = ray.remote(PipeGCNWorkerCore)
            for w in range(self.num_workers):
                resources = {"num_gpus": 1} if self.device == "cuda" else {"num_cpus": 1}
                actor = actor_cls.options(**resources).remote(
                    worker_id=w,
                    num_workers=self.num_workers,
                    train_seed_global_ids=seeds_per_worker[w],
                    full_x=self.graph["x"],
                    full_y=self.graph["y"],
                    full_edge_index=self.graph["edge_index"],
                    partition_assignment=self.partition_assignment,
                    config=worker_config,
                    mailbox=self.mailbox,
                    device="cuda" if self.device == "cuda" else "cpu",
                )
                self._ray_workers.append(actor)
        else:
            for w in range(self.num_workers):
                worker = PipeGCNWorkerCore(
                    worker_id=w,
                    num_workers=self.num_workers,
                    train_seed_global_ids=seeds_per_worker[w],
                    full_x=self.graph["x"],
                    full_y=self.graph["y"],
                    full_edge_index=self.graph["edge_index"],
                    partition_assignment=self.partition_assignment,
                    config=worker_config,
                    mailbox=self.mailbox,
                    device="cpu",
                    sleep_fn=self._threads_sleep,
                )
                self._inprocess_workers.append(worker)
        self.setup_seconds = self.clock() - t0
        if self.use_ray:
            import ray

            effective_configs = ray.get([actor.effective_config.remote() for actor in self._ray_workers])
        else:
            effective_configs = [w.effective_config() for w in self._inprocess_workers]
        if self.cost_options:
            self.setup_seconds = self.clock() - t0
        return {
            "num_workers": self.num_workers,
            "device": self.device,
            "setup_seconds": self.setup_seconds,
            **self.cost_options,
            "refresh_request_protocol": REFRESH_REQUEST_PROTOCOL,
            "partition": self._partition_receipt(seeds_per_worker),
            "effective_configs": effective_configs,
            "graph_receipt": self.graph_receipt,
        }

    def _partition_receipt(self, seeds_per_worker: List[torch.Tensor]) -> Dict[str, Any]:
        stats = []
        for w in range(self.num_workers):
            topo = V2Topology(w, self.num_workers, self.graph["edge_index"], self.partition_assignment)
            stats.append(topo.stats())
            stats[-1]["train_seeds"] = int(seeds_per_worker[w].numel())
        return {
            "strategy": "v2_deterministic_round_robin",
            "assignment_sha256": hashlib.sha256(self.partition_assignment.numpy().tobytes()).hexdigest(),
            "workers": stats,
        }

    def generate_initial_state(self, arch_spec: Dict[str, Any], seed: int) -> Dict[str, torch.Tensor]:
        normalized = validate_arch_spec(arch_spec)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            model = ModelBuilder.build_model(
                normalized,
                int(self.graph["x"].size(1)),
                self.num_classes,
                {"hidden_dropout": float(self.config["hidden_dropout"])},
            )
        return model.state_dict_neutral()

    def _call_all(
        self,
        method: str,
        *,
        args: Tuple = (),
        concurrent: bool = True,
        join_timeout: float = 900.0,
        collect: bool = False,
    ) -> List[Any]:
        if self.use_ray:
            import time as _time
            import ray

            futures = [getattr(actor, method).remote(*args) for actor in self._ray_workers]
            remaining = list(futures)
            results_by_ref = {}
            errors_by_ref: Dict[int, BaseException] = {}
            deadline = _time.monotonic() + join_timeout
            failure: Optional[BaseException] = None
            while remaining:
                done, remaining = ray.wait(
                    remaining, num_returns=len(remaining), timeout=max(0.05, min(5.0, deadline - _time.monotonic()))
                )
                for ref in done:
                    try:
                        results_by_ref[futures.index(ref)] = ray.get(ref)
                    except BaseException as exc:
                        failure = failure or exc
                        errors_by_ref[futures.index(ref)] = exc
                        self.cancel(f"ray-worker-failed-{method}: {exc}")
                if failure is not None and collect:
                    grace_deadline = _time.monotonic() + 30.0
                    while remaining and _time.monotonic() < grace_deadline:
                        done, remaining = ray.wait(remaining, num_returns=len(remaining), timeout=5.0)
                        for ref in done:
                            try:
                                results_by_ref[futures.index(ref)] = ray.get(ref)
                            except BaseException as exc:
                                errors_by_ref[futures.index(ref)] = exc
                    if remaining:
                        raise PipeGCNBackendError(f"{method}: 失败后同伴 worker 未在收尾窗口内停止（run 失败）")
                    return [
                        (True, results_by_ref[i]) if i in results_by_ref else (False, errors_by_ref[i])
                        for i in range(len(futures))
                    ]
                if failure is not None:
                    grace_deadline = _time.monotonic() + 30.0
                    while remaining and _time.monotonic() < grace_deadline:
                        done, remaining = ray.wait(remaining, num_returns=len(remaining), timeout=5.0)
                    raise failure
                if _time.monotonic() > deadline:
                    self.cancel(f"ray-wait-timeout-{method}")
                    raise PipeGCNBackendError(f"ray 等待 {method} 超过 {join_timeout}s")
            if collect:
                return [(True, results_by_ref[i]) for i in range(len(futures))]
            return [results_by_ref[i] for i in range(len(futures))]
        if not concurrent or self.num_workers == 1:
            if collect:
                outcomes = []
                for worker in self._inprocess_workers:
                    try:
                        outcomes.append((True, getattr(worker, method)(*args)))
                    except Exception as exc:
                        outcomes.append((False, exc))
                        self.cancel(f"worker-failed-{method}: {type(exc).__name__}: {exc}")
                return outcomes
            return [getattr(worker, method)(*args) for worker in self._inprocess_workers]
        import threading
        import time as _time

        results: List[Any] = [None] * self.num_workers
        errors: List[Optional[BaseException]] = [None] * self.num_workers

        def run(index: int) -> None:
            try:
                results[index] = getattr(self._inprocess_workers[index], method)(*args)
            except BaseException as exc:
                errors[index] = exc
                self.cancel(f"worker-{index}-failed-{method}: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(self.num_workers)]
        for thread in threads:
            thread.start()
        deadline = _time.monotonic() + join_timeout
        for thread in threads:
            thread.join(timeout=max(0.1, deadline - _time.monotonic()))
        if any((t.is_alive() for t in threads)):
            raise PipeGCNBackendError(f"worker 线程在 {join_timeout}s 内未结束（{method}）")
        if collect:
            return [(err is None, results[i] if err is None else err) for i, err in enumerate(errors)]
        if any((err is not None for err in errors)):
            first = next((err for err in errors if err is not None))
            raise first
        return results

    def run_candidate(
        self,
        instance_id: str,
        arch_spec: Dict[str, Any],
        epochs: int,
        *,
        init_state: Optional[Dict[str, torch.Tensor]] = None,
        init_seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        normalized = validate_arch_spec(arch_spec)
        digest = model_schema_digest(normalized)
        if instance_id in self._used_instances:
            raise PipeGCNBackendError(
                f"instance_id {instance_id!r} 已被使用过（fresh 候选不复用实例 id；续训用 continue_candidate）"
            )
        if init_state is None:
            if init_seed is None:
                raise PipeGCNBackendError("fresh 候选需要 init_state 或 init_seed（共同初始化）")
            init_state = self.generate_initial_state(normalized, init_seed)
        candidate_started = self.clock()
        if self.numerical_failure_protocol is not None and self._cancelled_reason is not None:
            raise PipeGCNBackendError(f"上一候选以非数值失败取消（{self._cancelled_reason}），run 终止")
        self.mailbox.begin_context(instance_id)
        self._used_instances.add(instance_id)
        self._active_instance = instance_id
        self._active_instance_arch = normalized
        self._active_instance_digest = digest
        begin_receipts = self._call_all("begin_candidate", args=(instance_id, normalized, init_state), concurrent=False)
        result = self._run_active_candidate(instance_id, int(epochs))
        result["begin_receipts"] = begin_receipts
        result["candidate_wall_seconds"] = self.clock() - candidate_started
        return result

    @native_scope("candidate_train", driver=True)
    def _run_active_candidate(self, instance_id: str, epochs: int) -> Dict[str, Any]:
        started = time.perf_counter()
        if self.progress is not None:
            self.progress.emit("train_begin", instance=instance_id, epochs_in_call=epochs)
        try:
            result = self._run_active_candidate_impl(instance_id, epochs)
        except BaseException as exc:
            if self.progress is not None:
                self.progress.emit("train_failed", instance=instance_id, error=type(exc).__name__)
            raise
        if self.progress is not None:
            records = result["epoch_records"]
            failure = result.get("numerical_failure") or {}
            completed_updates = sum((sum(r["steps"]) for r in records))
            completed_seeds = sum((r["total_exposure"] for r in records))
            if result["status"] == "trained":
                updates, seeds = (completed_updates, completed_seeds)
            else:
                updates, seeds = (failure.get("completed_batches"), failure.get("seed_exposures"))
            self.progress.emit(
                "train_end",
                instance=instance_id,
                status=result["status"],
                epochs_completed=len(records),
                train_call_wall_s=time.perf_counter() - started,
                updates=updates,
                seeds=seeds,
                total_work_known=updates is not None and seeds is not None,
                completed_epoch_updates=completed_updates,
                completed_epoch_seeds=completed_seeds,
            )
        return result

    def _run_active_candidate_impl(self, instance_id: str, epochs: int) -> Dict[str, Any]:
        candidate_started = self.clock()
        epoch_records: List[Dict[str, Any]] = []
        current_state: Optional[Dict[str, torch.Tensor]] = None
        failure: Optional[BaseException] = None
        numerical_failure: Optional[Dict[str, Any]] = None
        try:
            for epoch in range(int(epochs)):
                t0 = self.clock()
                if self.numerical_failure_protocol is not None:
                    outcomes = self._call_all("train_epoch", args=(self.steps_per_epoch,), collect=True)
                    numeric = self._classify_epoch_outcomes(outcomes)
                    if numeric is not None:
                        numerical_failure = self._numerical_failure_envelope(
                            instance_id, epoch, numeric, outcomes, epoch_records, candidate_started
                        )
                        break
                    epoch_results = [value for _, value in outcomes]
                else:
                    epoch_results = self._call_all("train_epoch", args=(self.steps_per_epoch,))
                just_ran_epoch = int(epoch_results[0]["epoch"])
                stage_wall = self.clock() - t0
                exposures = [r["n_seeds"] for r in epoch_results]
                states = [r["state"] for r in epoch_results]
                total_exposure = float(sum(exposures))
                if total_exposure <= 0:
                    raise PipeGCNBackendError(
                        f"候选 {instance_id} epoch {epoch}: 全部 worker 曝光为零（weights={exposures}）"
                    )
                t1 = self.clock()
                aggregated = native_call(
                    "COMM/SYNC", "parameter_aggregate", aggregate_weighted, states, exposures, cuda=False
                )
                if self.numerical_failure_protocol is not None:
                    bad = [
                        k
                        for k, v in aggregated.items()
                        if torch.is_floating_point(v) and (not bool(torch.isfinite(v).all()))
                    ]
                    if bad:
                        numerical_failure = self._numerical_failure_envelope(
                            instance_id,
                            epoch,
                            [
                                {
                                    "kind": NON_FINITE_STATE,
                                    "worker_id": w,
                                    "location": f"pipegcn_driver_aggregate_epoch{epoch}",
                                    "completed_batches": int(r["n_steps"]),
                                    "seed_exposures": int(r["n_seeds"]),
                                }
                                for w, r in enumerate(epoch_results)
                            ],
                            [],
                            epoch_records,
                            candidate_started,
                        )
                        break
                current_state = aggregated
                just_ran_epoch = int(epoch_results[0]["epoch"])
                native_call(
                    "COMM/SYNC",
                    "state_broadcast",
                    self._call_all,
                    "load_aggregated_state",
                    args=(aggregated, just_ran_epoch + 1),
                    concurrent=False,
                    cuda=False,
                )
                aggregation_seconds = self.clock() - t1
                worker_seconds = {
                    key: sum((float(r["timing"].get(key, 0.0)) for r in epoch_results))
                    for key in epoch_results[0]["timing"]
                }
                semantics = {r.get("record_semantics") for r in epoch_results}
                if len(semantics) != 1 or next(iter(semantics)) not in (None, "epoch_delta_v1"):
                    raise PipeGCNBackendError("mixed/unknown epoch record semantics")
                epoch_records.append(
                    {
                        **({"record_semantics": "epoch_delta_v1"} if semantics == {"epoch_delta_v1"} else {}),
                        "epoch": just_ran_epoch,
                        "exposures": exposures,
                        "total_exposure": total_exposure,
                        "steps": [r["n_steps"] for r in epoch_results],
                        "truncated": [r["truncated"] for r in epoch_results],
                        "batch_seed_counts": [r["batch_seed_counts"] for r in epoch_results],
                        "stage_wall_seconds": stage_wall,
                        "aggregation_seconds": aggregation_seconds,
                        "worker_seconds": worker_seconds,
                        "cache_stats": [r["cache_stats"] for r in epoch_results],
                        **(
                            {"snapshot_delivery": [r["snapshot_delivery"] for r in epoch_results]}
                            if self.config.get("snapshot_delivery") == "conditional_v1"
                            else {}
                        ),
                        **(
                            {"cache_index_reset": [r["cache_index_reset"] for r in epoch_results]}
                            if self.config.get("cache_index_reuse")
                            else {}
                        ),
                        "wait_events": [r["wait_events"] for r in epoch_results],
                        "sample_seeds": [r["sample_seed"] for r in epoch_results],
                        "refresh_receipts": [r["refresh_receipts"] for r in epoch_results],
                        "step_intervals": [r["step_intervals"] for r in epoch_results],
                        "compute_intervals": [r["compute_intervals"] for r in epoch_results],
                        "consumed_generations": [r["consumed_generations"] for r in epoch_results],
                        "refresh": {
                            "generations_published": [r["refresh_generations_published"] for r in epoch_results],
                            "node_exposures": [r["refresh_node_exposures"] for r in epoch_results],
                        },
                        "final_epoch": epoch == int(epochs) - 1,
                    }
                )
                if self.progress is not None:
                    self.progress.epoch(
                        epoch + 1,
                        epochs,
                        instance=instance_id,
                        epoch=just_ran_epoch + 1,
                        train_call_wall_s=stage_wall,
                        aggregate_broadcast_wall_s=aggregation_seconds,
                        updates=sum((r["n_steps"] for r in epoch_results)),
                        seeds=int(total_exposure),
                        worker_host_s_sum={
                            k: worker_seconds.get(k, 0.0)
                            for k in (
                                "sampling",
                                "data_transfer",
                                "forward",
                                "backward",
                                "optimizer",
                                "refresh_compute",
                                "comm_pull",
                                "wait",
                            )
                        },
                        timing="host_nonexclusive; cold_start parent excluded",
                        refresh_generations=sum((r["refresh_generations_published"] for r in epoch_results)),
                        refresh_nodes=sum((r["refresh_node_exposures"] for r in epoch_results)),
                    )
        except (PipeGCNWorkerCancelled, PipeGCNWaitTimeout, PipeGCNBackendError) as exc:
            if self.numerical_failure_protocol is not None:
                raise
            failure = exc
        except RuntimeError as exc:
            if self.numerical_failure_protocol is not None:
                raise
            failure = exc
        if numerical_failure is not None:
            self.mailbox.clear_cancel(f"candidate-{instance_id}-numerical-failure-terminal")
            self._cancelled_reason = None
            return {
                "instance_id": instance_id,
                "arch_spec": self._active_arch(instance_id),
                "schema_digest": self._active_digest(instance_id),
                "epochs": int(epochs),
                "epoch_records": epoch_records,
                "final_state": None,
                "candidate_wall_seconds": self.clock() - candidate_started,
                "status": "numerical_failure",
                "numerical_failure": numerical_failure,
                "eval_count": 0,
            }
        candidate_wall = self.clock() - candidate_started
        result: Dict[str, Any] = {
            "instance_id": instance_id,
            "arch_spec": self._active_arch(instance_id),
            "schema_digest": self._active_digest(instance_id),
            "epochs": int(epochs),
            "epoch_records": epoch_records,
            "final_state": None if failure else current_state,
            "candidate_wall_seconds": candidate_wall,
            "status": "failed" if failure else "trained",
            "eval_count": 0,
        }
        if failure is not None:
            result["failure"] = f"{type(failure).__name__}: {failure}"
            self.cancel(f"candidate-{instance_id}-failed: {failure}")
        return result

    def _classify_epoch_outcomes(self, outcomes: List[Tuple[bool, Any]]) -> Optional[List[Dict[str, Any]]]:
        errors = [value for ok, value in outcomes if not ok]
        if not errors:
            return None
        numeric = []
        others = []
        for exc in errors:
            detail = numerical_failure_detail(exc)
            if detail is not None:
                numeric.append(detail)
            elif _is_cancel(exc):
                continue
            else:
                others.append(exc)
        if others:
            raise others[0]
        if not numeric:
            raise errors[0]
        return numeric

    def _numerical_failure_envelope(
        self, instance_id, epoch, numeric, outcomes, epoch_records, candidate_started
    ) -> Dict[str, Any]:
        prior_batches = sum((sum((int(n) for n in rec["steps"])) for rec in epoch_records))
        prior_seeds = sum((int(rec["total_exposure"]) for rec in epoch_records))
        per_worker: Dict[int, Dict[str, int]] = {}
        for detail in numeric:
            per_worker[int(detail["worker_id"])] = {
                "completed_batches": int(detail["completed_batches"]),
                "seed_exposures": int(detail["seed_exposures"]),
                "status": "numerical_failure",
            }
        for index, (ok, value) in enumerate(outcomes):
            if index in per_worker:
                continue
            if ok:
                per_worker[index] = {
                    "completed_batches": int(value["n_steps"]),
                    "seed_exposures": int(value["n_seeds"]),
                    "status": "completed_epoch",
                }
            else:
                work = _epoch_work_of(value)
                if work is None:
                    raise PipeGCNBackendError(
                        f"候选 {instance_id} 数值失败后 worker {index} 的实际工作量缺失（run 不完整）"
                    )
                per_worker[index] = {
                    "completed_batches": int(work["completed_batches"]),
                    "seed_exposures": int(work["seed_exposures"]),
                    "status": "cancelled",
                }
        missing = sorted(set(range(self.num_workers)) - set(per_worker))
        if missing:
            raise PipeGCNBackendError(f"候选 {instance_id} 数值失败工作量缺少 worker {missing}（run 不完整）")
        epoch_batches = sum((v["completed_batches"] for v in per_worker.values()))
        epoch_seeds = sum((v["seed_exposures"] for v in per_worker.values()))
        first = numeric[0]
        return {
            "numerical_failure_protocol": self.numerical_failure_protocol,
            "kind": first["kind"],
            "instance": instance_id,
            "phase": "search",
            "worker_ids": sorted({int(d["worker_id"]) for d in numeric}),
            "location": str(first.get("location")),
            "failed_epoch": int(epoch),
            "completed_epochs": len(epoch_records),
            "completed_batches": prior_batches + epoch_batches,
            "seed_exposures": prior_seeds + epoch_seeds,
            "failed_epoch_per_worker": {str(k): v for k, v in sorted(per_worker.items())},
            "elapsed_seconds": float(self.clock() - candidate_started),
            "worker_failures": [dict(d) for d in numeric],
        }

    def continue_candidate(self, instance_id: str, epochs: int) -> Dict[str, Any]:
        if instance_id != self._active_instance:
            raise PipeGCNBackendError(f"continue_candidate: 活跃候选为 {self._active_instance!r}，请求 {instance_id!r}")
        return self._run_active_candidate(instance_id, int(epochs))

    @native_scope("native_score", driver=True)
    def evaluate_full_val(self, arch_spec: Dict[str, Any], state: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        t0 = self.clock()
        normalized = validate_arch_spec(arch_spec)
        model = ModelBuilder.build_model(
            normalized,
            int(self.graph["x"].size(1)),
            self.num_classes,
            {"hidden_dropout": float(self.config["hidden_dropout"])},
        )
        bad = [k for k, v in state.items() if torch.is_floating_point(v) and (not bool(torch.isfinite(v).all()))]
        if bad:
            raise CandidateNumericalFailure(
                f"full-val 末态含 NaN/Inf: {bad[:4]}",
                detail={
                    "kind": NON_FINITE_STATE,
                    "worker_id": 0,
                    "location": "pipegcn_full_val:state",
                    "completed_batches": 0,
                    "seed_exposures": 0,
                },
            )
        model.load_state_dict_neutral(state)
        model.eval()
        val_mask = self.graph.get("val_mask")
        if val_mask is None or int(val_mask.sum()) == 0:
            raise PipeGCNBackendError("图缺少非空 val_mask（full-val 端点不可用）")
        inference = {}
        view = None
        if self.eval_streaming is not None:
            from baselines.native.core.pg_streaming_eval import make_view

            x = self.graph["x"]
            if x.device.type != "cpu" or x.dtype != torch.float32:
                raise ValueError("PG streaming validation requires CPU FP32 features")
            for start in range(0, x.size(0), self.eval_streaming["node_chunk"]):
                if not bool(torch.isfinite(x[start : start + self.eval_streaming["node_chunk"]]).all()):
                    raise ValueError("PG streaming graph contains nonfinite features")
            view = make_view(model, self.eval_streaming)
            inference = {"inference": view.receipt()}
        with torch.no_grad():
            try:
                logits = (view if view is not None else model)(self.graph["x"], self.graph["edge_index"])
            except ValueError as exc:
                if view is None or str(exc) not in {
                    "nonfinite features/output",
                    "nonfinite projected attention",
                    "nonfinite GAT output",
                }:
                    raise
                raise CandidateNumericalFailure(
                    "full-val streaming output contains NaN/Inf",
                    detail={
                        "kind": NON_FINITE_LOGITS,
                        "worker_id": 0,
                        "location": "pipegcn_full_val:before_argmax",
                        "completed_batches": 0,
                        "seed_exposures": 0,
                    },
                ) from exc
            if view is not None and inference["inference"] != view.receipt():
                raise ValueError("PG streaming implementation changed during validation")
            if not bool(torch.isfinite(logits).all()):
                raise CandidateNumericalFailure(
                    "full-val logits 含 NaN/Inf",
                    detail={
                        "kind": NON_FINITE_LOGITS,
                        "worker_id": 0,
                        "location": "pipegcn_full_val:before_argmax",
                        "completed_batches": 0,
                        "seed_exposures": 0,
                    },
                )
            preds = logits[val_mask].argmax(dim=1)
            labels = self.graph["y"][val_mask]
            correct = int((preds == labels).sum())
        total = int(val_mask.sum())
        accuracy = correct / total if total else 0.0
        return {
            "endpoint": "cpu_full_val_v1",
            **inference,
            "num_val_nodes": total,
            "correct": correct,
            "accuracy": accuracy,
            "eval_seconds": self.clock() - t0,
            "eval_count": 1,
        }

    def _active_arch(self, instance_id: str) -> Dict[str, Any]:
        if self._active_instance_arch is not None:
            return self._active_instance_arch
        if self._inprocess_workers:
            return self._inprocess_workers[0].current_arch()
        raise PipeGCNBackendError("无活跃 worker")

    def _active_digest(self, instance_id: str) -> str:
        if self._active_instance_digest is not None:
            return self._active_instance_digest
        if self._inprocess_workers:
            return self._inprocess_workers[0].current_digest()
        raise PipeGCNBackendError("无活跃 worker")

    def cancel(self, reason: str) -> None:
        self._cancelled_reason = str(reason)
        self.mailbox.signal_cancel(str(reason))

    def cancelled_reason(self) -> Optional[str]:
        return self._cancelled_reason

    def mailbox_events_serializable(self) -> List[dict]:

        def _num(value: Any) -> Any:
            return float(value) if isinstance(value, (int, float)) else value

        events = []
        for event in self.mailbox.events():
            events.append(
                {
                    "kind": event.kind,
                    "source": event.source,
                    "target": event.target,
                    "instance": event.instance,
                    "epoch": event.epoch,
                    "generation": event.generation,
                    "at": _num(event.at),
                    "detail": event.detail,
                }
            )
        return events

    def shutdown(self):
        release = None
        try:
            if self.config.get("feature_storage") == "gpu_resident_v1":
                release = self._call_all("release_inputs", concurrent=False, join_timeout=60.0)
            return release
        finally:
            if self.use_ray:
                for actor in self._ray_workers:
                    try:
                        import ray

                        ray.kill(actor)
                    except Exception:
                        pass
                self._ray_workers = []
            self._inprocess_workers = []
