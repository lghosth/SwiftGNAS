from __future__ import annotations
import time
from types import SimpleNamespace
from typing import Any


def train_final_small_groups(worker: Any, tasks: list[Any], *, final_seed: int, config: dict[str, Any]):
    from swiftgnas.execution.eval_streaming import training_streaming_kwargs
    from swiftgnas.execution.trainers.eval_timing import eval_timer
    from swiftgnas.execution.trainers.run_telemetry import collection_scope
    from swiftgnas.execution.trainers.small_group import (
        FreshFinalCandidate,
        train_small_group_cpu,
        train_small_group_cuda,
    )
    from swiftgnas.runtime.method.paper_runtime import (
        FinalNumericalFailureV1,
        TimedWorkerBatchV1,
        ValidationOnlyFinalResultV1,
        effective_final_seed_v1,
        final_checkpoint_identity_v1,
    )

    if not config.get("validation_only_seal") or config.get("evaluation_roles") != "val_only":
        raise ValueError("N1 small-group F requires sealed val-only independent fresh training")
    if not tasks or len({t.proposal_id for t in tasks}) != len(tasks):
        raise ValueError("N1 F requires nonempty distinct tasks")
    worker._retained_final_champion = None
    started = time.perf_counter()
    rows = []
    train = train_small_group_cuda if str(worker.device).startswith("cuda") else train_small_group_cpu
    try:
        with eval_timer() as timer:
            for offset in range(0, len(tasks), 2):
                group = tasks[offset : offset + 2]
                specs = []
                for task in group:

                    def factory(seed, task=task):
                        record = SimpleNamespace(idx=0, candidate=task.candidate)
                        return worker._build_model(record, list(task.candidate.prefix.node_ids), model_seed=seed)

                    specs.append(
                        FreshFinalCandidate(
                            task.proposal_id, effective_final_seed_v1(final_seed, task.proposal_id), factory
                        )
                    )
                ids = [t.proposal_id for t in group]
                with collection_scope(
                    config.get("run_telemetry_v1", False),
                    journal_dir=config.get("run_telemetry_journal_dir"),
                    timing_profile=config.get("timing_profile"),
                    instance_ids=ids,
                    scope_id="final-small-group:" + ":".join(ids),
                    stage="final",
                    worker_id=worker.worker_id,
                    device=str(worker.device),
                    fidelity="full",
                    includes_model_construction=True,
                ) as trace:
                    result = train(
                        specs,
                        worker.dataset,
                        num_epochs=int(config["num_epochs"]),
                        batch_size=config["batch_size"],
                        fan_out=config["fan_out"],
                        lr=config["lr"],
                        weight_decay=config["weight_decay"],
                        eval_streaming=config.get("eval_streaming"),
                        numerical_failure_protocol=config.get("numerical_failure_protocol"),
                        run_telemetry=trace,
                        worker_id=worker.worker_id,
                    )
                for failed in result.failures:
                    rows.append(
                        FinalNumericalFailureV1(
                            failed["instance"],
                            worker.worker_id,
                            failed,
                            run_telemetry=trace.for_instance(failed["instance"]) if trace is not None else None,
                        )
                    )
                for trained in result.candidates:
                    checkpoint = final_checkpoint_identity_v1(
                        protocol="validation_only_fresh_v1",
                        proposal_id=trained.proposal_id,
                        effective_seed=trained.seed,
                    )
                    rows.append(
                        ValidationOnlyFinalResultV1(
                            trained.proposal_id,
                            worker.worker_id,
                            trained.validation_accuracy,
                            checkpoint,
                            run_telemetry=trace.for_instance(trained.proposal_id) if trace is not None else None,
                        )
                    )
                    if config.get("retain_champion_model"):
                        old: dict[str, Any] | None = worker._retained_final_champion
                        if old is None or (-trained.validation_accuracy, trained.proposal_id) < (
                            -old["validation_accuracy"],
                            old["proposal_id"],
                        ):
                            worker._retained_final_champion = {
                                "proposal_id": trained.proposal_id,
                                "checkpoint_identity": checkpoint,
                                "validation_accuracy": trained.validation_accuracy,
                                "model": trained.model,
                                **training_streaming_kwargs(config.get("eval_streaming")),
                            }
                if {r.proposal_id for r in rows} != {t.proposal_id for t in tasks[: offset + len(group)]}:
                    raise ValueError("N1 F returned an incomplete candidate vector")
        return TimedWorkerBatchV1(
            "final",
            worker.worker_id,
            tuple(rows),
            time.perf_counter() - started,
            timer.seconds if timer.observation is not None else None,
            timer.observation,
        )
    except BaseException:
        worker._retained_final_champion = None
        raise
