from __future__ import annotations
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

__all__ = ["HierarchicalRoundResultV1", "HierarchicalSearchLoopV1", "SearchLoopConfigV1", "round_to_metrics_dict"]


@dataclass
class SearchLoopConfigV1:
    num_rounds: int = 50
    gpu_count: int = 1


@dataclass
class HierarchicalRoundResultV1:
    round_id: int
    candidates_proposed: int
    candidates_pruned: int
    candidates_evaluated: int
    unique_prefixes: int
    ref_cache_hits: int
    ref_cache_misses: int
    evictions: list[int]
    gpu_allocation: dict[int, int]
    avg_proxy_val: float
    best_proxy_val: float
    elapsed_seconds: float
    dispatch: list[dict[str, Any]] = field(default_factory=list)
    per_worker_busy_seconds: list[float] = field(default_factory=list)
    worker_busy_max_seconds: float = 0.0
    controller_seconds: float = 0.0
    overhead_seconds: float = 0.0
    hier_plan_round_seconds: float = 0.0
    hier_prepare_seconds: float = 0.0
    hier_execute_outer_seconds: float = 0.0
    hier_commit_outer_seconds: float = 0.0
    hier_result_seconds: float = 0.0
    hier_round_wall_seconds: float = 0.0
    commit_sub_spans: dict[str, float] = field(default_factory=dict)
    prepare_sub_spans: dict[str, float] = field(default_factory=dict)
    execute_sub_spans: dict[str, float] = field(default_factory=dict)
    history_commit_receipt: dict[str, Any] | None = None
    fi_matched_state: dict[str, Any] | None = None
    partial_anytime_backfill_receipt: dict[str, Any] | None = None
    numerical_failure_receipt: dict[str, Any] | None = None


def round_to_metrics_dict(rr: HierarchicalRoundResultV1) -> dict[str, Any]:
    payload = {
        "round": rr.round_id,
        "proposed": rr.candidates_proposed,
        "pruned": rr.candidates_pruned,
        "evaluated": rr.candidates_evaluated,
        "avg_val": round(rr.avg_proxy_val, 4),
        "best_val": round(rr.best_proxy_val, 4),
        "prefixes": rr.unique_prefixes,
        "evictions": len(rr.evictions),
        "elapsed_seconds": round(rr.elapsed_seconds, 3),
        "dispatch": rr.dispatch,
        "dispatch_wall_sum": round(sum((float(d.get("wall_seconds", 0.0) or 0.0) for d in rr.dispatch)), 3),
        "per_worker_busy_seconds": list(rr.per_worker_busy_seconds),
        "worker_busy_max_seconds": round(rr.worker_busy_max_seconds, 3),
        "controller_seconds": round(rr.controller_seconds, 3),
        "overhead_seconds": round(rr.overhead_seconds, 3),
        "hier_plan_round_seconds": round(rr.hier_plan_round_seconds, 3),
        "hier_prepare_seconds": round(rr.hier_prepare_seconds, 3),
        "hier_execute_outer_seconds": round(rr.hier_execute_outer_seconds, 3),
        "hier_commit_outer_seconds": round(rr.hier_commit_outer_seconds, 3),
        "hier_result_seconds": round(rr.hier_result_seconds, 3),
        "hier_round_wall_seconds": round(rr.hier_round_wall_seconds, 3),
        "commit_sub_spans": {k: round(float(v), 5) for k, v in rr.commit_sub_spans.items()},
        "commit_span_residual_seconds": round(
            rr.hier_commit_outer_seconds - sum((float(v) for v in rr.commit_sub_spans.values())), 5
        ),
        "prepare_sub_spans": {k: round(float(v), 5) for k, v in rr.prepare_sub_spans.items()},
        "prepare_span_residual_seconds": round(
            rr.hier_prepare_seconds - sum((float(v) for v in rr.prepare_sub_spans.values())), 5
        ),
        "execute_sub_spans": {k: round(float(v), 5) for k, v in rr.execute_sub_spans.items()},
        "execute_span_residual_seconds": round(
            rr.hier_execute_outer_seconds - sum((float(v) for v in rr.execute_sub_spans.values())), 5
        ),
    }
    if rr.history_commit_receipt is not None:
        payload["fi_sc_acp_history_commit_receipt_v1"] = dict(rr.history_commit_receipt)
    if rr.fi_matched_state is not None:
        payload["fi_sc_acp_matched_state_v1"] = dict(rr.fi_matched_state)
    if rr.partial_anytime_backfill_receipt is not None:
        payload["fi_sc_acp_partial_anytime_backfill_receipt_v1"] = dict(rr.partial_anytime_backfill_receipt)
    if rr.numerical_failure_receipt is not None:
        payload["numerical_failure_receipt_v1"] = dict(rr.numerical_failure_receipt)
    return payload


def _fi_matched_state_if_armed(transaction: Any, plan: Any, prepared: Any) -> dict[str, Any] | None:
    if getattr(transaction, "fi_sc_acp_arm", "off") == "off":
        return None
    raise RuntimeError("Research-only execution is not distributed")


def _partial_anytime_receipt_if_armed(transaction: Any) -> dict[str, Any] | None:
    receipt = getattr(transaction, "last_partial_anytime_backfill_receipt", None)
    return None if receipt is None else dict(receipt)


def _canonical_bank_entries_by_fingerprint(transaction: Any) -> dict[str, Any]:
    bank = getattr(transaction, "bank", None)
    entries = tuple(getattr(bank, "entries", None) or ())
    if not entries:
        raise RuntimeError(
            "hierarchical dispatch telemetry requires the transaction's typed CanonicalPrefixBank to attribute prefix fingerprints to operators"
        )
    by_fingerprint: dict[str, Any] = {}
    for entry in entries:
        fingerprint = str(entry.runtime_prefix_fingerprint)
        if fingerprint in by_fingerprint:
            raise RuntimeError(f"canonical prefix bank repeats runtime fingerprint {fingerprint}")
        by_fingerprint[fingerprint] = entry
    return by_fingerprint


def _dispatch_prefix_attribution(task: Any, entries_by_fingerprint: Mapping[str, Any]) -> dict[str, Any]:
    fingerprint = str(task.prefix_fingerprint)
    entry = entries_by_fingerprint.get(fingerprint)
    if entry is None:
        raise RuntimeError(
            f"dispatch task {task.task_digest} references prefix fingerprint {fingerprint} that is not in the canonical prefix bank"
        )
    return {
        "prefix_bank_idx": int(entry.bank_idx),
        "prefix_operator": str(entry.operator),
        "prefix_family": str(entry.family),
    }


def _dispatch_telemetry(policy: Any, committed: Any, transaction: Any) -> list[dict[str, Any]]:
    if getattr(policy, "active_prefix_count_mode", "fixed_gpu") == "fixed_gpu" or committed.placement is None:
        return []
    tasks = tuple(committed.placement.tasks)
    if not tasks:
        return []
    entries_by_fingerprint = _canonical_bank_entries_by_fingerprint(transaction)
    return [
        {
            "task_digest": task.task_digest,
            "prefix_fingerprint": task.prefix_fingerprint,
            **_dispatch_prefix_attribution(task, entries_by_fingerprint),
            "chunk_ordinal": task.chunk_ordinal,
            "candidate_count": task.candidate_count,
            "worker_idx": placement.assigned_worker_id,
            "worker_count": placement.worker_count,
            "assignment_order": placement.assignment_order,
            "placement_digest": placement.placement_digest,
            "effective_worker_count": committed.placement.effective_worker_count,
            "idle_worker_reasons": dict(committed.placement.idle_worker_reasons),
        }
        for task, placement in zip(tasks, committed.placement.placements, strict=True)
    ]


class HierarchicalSearchLoopV1:
    def __init__(
        self,
        *,
        config: SearchLoopConfigV1,
        hierarchical_transaction: Any,
        prefix_policy: Any = None,
        hierarchical_dispatch: Any = None,
        budget_controller: Any = None,
    ) -> None:
        self.config = config
        self.hierarchical_transaction = hierarchical_transaction
        self.prefix_policy = prefix_policy
        self.hierarchical_dispatch = hierarchical_dispatch
        self.budget_controller = budget_controller
        self._all_results: list[tuple[Any, float]] = []
        self._round_results: list[HierarchicalRoundResultV1] = []

    def run(self) -> tuple[list[tuple[Any, float]], list[HierarchicalRoundResultV1]]:
        transaction = self.hierarchical_transaction
        policy = self.prefix_policy or getattr(transaction, "policy", None)
        if transaction is None or policy is None:
            raise RuntimeError("hierarchical_v1 requires an injected typed transaction runtime")
        start_round = int(getattr(transaction, "next_round_id", 0))
        for round_id in range(start_round, self.config.num_rounds):
            _rw0 = time.perf_counter()
            budget_pending = None
            try:
                _t = time.perf_counter()
                plan = policy.plan_round(round_id)
                _hier_plan = time.perf_counter() - _t
                _t = time.perf_counter()
                prepared = transaction.prepare(plan)
                _hier_prepare = time.perf_counter() - _t
                if self.budget_controller is not None:
                    self._freeze_round_budget(round_id, transaction)
                self._freeze_round_reference_expectation(policy, plan, transaction)
                _t = time.perf_counter()
                if self.hierarchical_dispatch is None:
                    outcomes, attempt_count = transaction.execute(prepared)
                else:
                    outcomes, attempt_count = transaction.execute(prepared, dispatch=self.hierarchical_dispatch)
                _hier_exec = time.perf_counter() - _t
                _hier_execute_subspans = getattr(transaction, "_last_execute_subspans", None)
                if self.budget_controller is not None:
                    budget_pending = self._prepare_budget_commit(round_id, prepared, transaction)
                reference_pending = self._prepare_round_reference_commit(policy, plan, transaction)
                _t = time.perf_counter()
                committed = transaction.commit(
                    prepared, outcomes, attempt_count=attempt_count, reference_commit=reference_pending
                )
                _hier_commit = time.perf_counter() - _t
                if budget_pending is not None:
                    self.budget_controller.apply_commit(budget_pending)
                    budget_pending = None
            except Exception:
                transaction.abort()
                raise
            _res0 = time.perf_counter()
            by_id = {outcome.proposal_id: outcome for outcome in committed.outcomes}
            values: list[float] = []
            for item in prepared.proposals:
                outcome = by_id[item.proposal_id]
                if outcome.kind.value == "complete_success" and outcome.validation_accuracy is not None:
                    score = float(outcome.validation_accuracy)
                    values.append(score)
                    if item.candidate is not None:
                        self._all_results.append((item.candidate, score))
            failure_outcomes = [outcome for outcome in committed.outcomes if outcome.kind.value == "numerical_failure"]
            numerical_failure_receipt = None
            if failure_outcomes:
                numerical_failure_receipt = {
                    "schema": "RoundNumericalFailureReceiptV1",
                    "round_id": round_id,
                    "failure_count": len(failure_outcomes),
                    "failures": [
                        {
                            "proposal_id": outcome.proposal_id,
                            "bank_idx": outcome.bank_idx,
                            "budget_stage": outcome.budget_stage,
                            "trained_epochs": outcome.trained_epochs,
                            "failure_detail": outcome.failure_detail,
                            "numerical_failure": dict(outcome.metadata),
                        }
                        for outcome in sorted(failure_outcomes, key=lambda item: item.proposal_id)
                    ],
                }
            all_vals = values
            result = HierarchicalRoundResultV1(
                round_id=round_id,
                candidates_proposed=len(prepared.proposals),
                candidates_pruned=sum((outcome.kind.value == "pruned_censored" for outcome in committed.outcomes)),
                candidates_evaluated=len(committed.outcomes),
                unique_prefixes=len(plan.selected_bank_indices),
                ref_cache_hits=0,
                ref_cache_misses=0,
                evictions=[],
                gpu_allocation={index: count for index, count in enumerate(plan.counts)}
                if getattr(policy, "active_prefix_count_mode", "fixed_gpu") == "fixed_gpu"
                else {
                    worker_id: sum(
                        (
                            task.candidate_count
                            for task, placement in zip(
                                committed.placement.tasks, committed.placement.placements, strict=True
                            )
                            if placement.assigned_worker_id == worker_id
                        )
                    )
                    for worker_id in range(self.config.gpu_count)
                },
                avg_proxy_val=mean(all_vals) if all_vals else 0.0,
                best_proxy_val=max(all_vals) if all_vals else 0.0,
                elapsed_seconds=0.0,
                history_commit_receipt=None
                if getattr(transaction, "fi_sc_acp_arm", "off") == "off"
                else dict(transaction.last_history_commit_receipt),
                fi_matched_state=_fi_matched_state_if_armed(transaction, plan, prepared),
                partial_anytime_backfill_receipt=_partial_anytime_receipt_if_armed(transaction),
                numerical_failure_receipt=numerical_failure_receipt,
                dispatch=_dispatch_telemetry(policy, committed, transaction),
            )
            self._round_results.append(result)
            result.hier_plan_round_seconds = _hier_plan
            result.hier_prepare_seconds = _hier_prepare
            result.hier_execute_outer_seconds = _hier_exec
            result.hier_commit_outer_seconds = _hier_commit
            result.commit_sub_spans = getattr(committed, "commit_sub_spans", None) or {}
            result.prepare_sub_spans = getattr(prepared, "prepare_sub_spans", None) or {}
            result.execute_sub_spans = _hier_execute_subspans or {}
            result.hier_result_seconds = time.perf_counter() - _res0
            result.hier_round_wall_seconds = time.perf_counter() - _rw0
        if getattr(transaction, "numerical_failure_protocol", None) and (not self._all_results):
            from swiftgnas.runtime.method.paper_runtime import NoValidFinalCandidateError

            raise NoValidFinalCandidateError(
                "search produced no_valid_candidate", failures=transaction.numerical_failure_ledger
            )
        if self.budget_controller is not None:
            archive = self.budget_controller.archive_view()
            rebuilt: list[tuple[Any, float]] = []
            for candidate, _feedback_score in self._all_results:
                proposal_id = str(candidate.proposal.proposal_id)
                entry = archive.get(proposal_id)
                if entry is None:
                    continue
                rebuilt.append((candidate, float(entry.selection_score)))
            rebuilt.sort(key=lambda item: (-float(item[1]), str(item[0].proposal.proposal_id)))
            return (rebuilt, self._round_results)
        self._all_results.sort(key=lambda item: item[1], reverse=True)
        return (self._all_results, self._round_results)

    @staticmethod
    def _freeze_round_reference_expectation(policy: Any, plan: Any, transaction: Any) -> None:
        expectation_for = getattr(policy, "reference_round_expectation", None)
        if not callable(expectation_for):
            return
        provider = getattr(transaction, "provider", None)
        setter = getattr(provider, "set_round_reference_expectation", None)
        if not callable(setter):
            raise RuntimeError("roundwise prefix policy requires a reference-aware provider")
        executor = getattr(provider, "executor", None)
        registry = getattr(executor, "reference_registry", None)
        if registry is not None and (not plan.is_exploration):
            policy.verify_reference_assets(registry, executor.arm_identity)
        setter(expectation_for(plan))

    @staticmethod
    def _prepare_round_reference_commit(policy: Any, plan: Any, transaction: Any) -> Any:
        preparer = getattr(policy, "prepare_reference_commit", None)
        if not callable(preparer):
            return None
        provider = getattr(transaction, "provider", None)
        execution = getattr(provider, "last_execution", None)
        alignment = None if execution is None else dict(execution.telemetry).get("reference_alignment")
        if alignment is None:
            raise RuntimeError("roundwise commit requires the executor reference-alignment artifact")
        return preparer(plan, list(alignment["prefixes"]))

    def _freeze_round_budget(self, round_id: int, transaction: Any) -> None:
        request = self.budget_controller.request_for_round(round_id)
        provider = getattr(transaction, "provider", None)
        set_round_budget = getattr(provider, "set_round_budget", None)
        if not callable(set_round_budget):
            raise RuntimeError("runtime-budget search loop requires a budget-aware provider")
        set_round_budget(request)

    def _prepare_budget_commit(self, round_id: int, prepared: Any, transaction: Any) -> Any:
        provider = getattr(transaction, "provider", None)
        execution = getattr(provider, "last_execution", None)
        budget_round = None if execution is None else dict(execution.telemetry).get("budget_round")
        if budget_round is None:
            raise RuntimeError(
                f"runtime-budget round {round_id} returned no budget result vector; treating as execution failure"
            )
        results: dict[str, dict[int, float]] = {}
        trained_epochs: dict[str, int] = {}
        failure_rows: dict[str, dict[str, Any]] = {}
        for row in budget_round.get("results", ()):
            proposal_id = str(row["proposal_id"])
            if proposal_id in results or proposal_id in failure_rows:
                raise ValueError(f"runtime-budget result vector duplicates {proposal_id!r}")
            failure = row.get("numerical_failure")
            if failure is not None:
                failure_rows[proposal_id] = dict(failure)
                continue
            scores: dict[int, float] = {}
            for raw_epoch, raw_score in dict(row["scores_by_epoch"]).items():
                scores[int(raw_epoch)] = float(raw_score)
            results[proposal_id] = scores
            trained_epochs[proposal_id] = int(row["trained_epochs"])
        for outcome in getattr(prepared, "proposals", ()):
            if int(outcome.round_id) != round_id:
                raise RuntimeError("prepared proposal round differs from the budget round")
        proposal_ids = [str(item.proposal_id) for item in prepared.proposals]
        observed = set(results) | set(failure_rows)
        if observed != set(proposal_ids):
            missing = sorted(set(proposal_ids) - observed)
            raise ValueError(f"runtime-budget round {round_id} result coverage mismatch (missing={missing!r})")
        success_ids = [proposal_id for proposal_id in proposal_ids if proposal_id in results]
        return self.budget_controller.prepare_commit(
            round_id, proposal_ids=success_ids, results=results, trained_epochs=trained_epochs
        )
