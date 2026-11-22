from __future__ import annotations
from types import SimpleNamespace
from typing import Any


def execute_group(payload, indices, *, dataset, device="cuda:0"):
    from swiftgnas.drivers.ray.arch_proxy_worker import ArchProxyWorkerCore
    from swiftgnas.drivers.ray.mps_final_protocol import state_digest, training_spec_digest, verify_candidate
    from swiftgnas.execution.runtime.canonical_reference import enable_execution_determinism_v1
    from swiftgnas.execution.runtime.domains import ensure_domain_registered
    from swiftgnas.execution.trainers.eval_timing import eval_timer
    from swiftgnas.execution.trainers.run_telemetry import collection_scope
    from swiftgnas.execution.trainers.small_group import (
        FreshFinalCandidate,
        train_small_group_cpu,
        train_small_group_cuda,
    )
    from swiftgnas.ir.registry import load_registry
    from swiftgnas.runtime.method.paper_runtime import effective_final_seed_v1, final_checkpoint_identity_v1

    if (
        not 1 <= len(indices) <= 2
        or any((type(i) is not int or not 0 <= i < len(payload["tasks"]) for i in indices))
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("joint client requires 1..2 distinct valid task indices")
    config = payload["config"]
    if (
        config.get("final_intra_gpu_mode") != "mps_small_group_v1"
        or not config.get("validation_only_seal")
        or config.get("evaluation_roles") != "val_only"
        or (config.get("eval_device") != "cpu")
        or (not config.get("batch_size"))
        or (not config.get("fan_out"))
    ):
        raise ValueError("joint F requires sealed minibatch/CPU evaluation and explicit joint identity")
    enable_execution_determinism_v1(payload["execution_determinism_mode"])
    ensure_domain_registered(dataset.domain)
    tasks = [payload["tasks"][i] for i in indices]
    context = SimpleNamespace(dataset=dataset, _registry=load_registry(), device=device, _torch_seed_base=0)
    specs = []
    build_model: Any = ArchProxyWorkerCore._build_model
    for task in tasks:

        def factory(seed, task=task):
            return build_model(
                context,
                SimpleNamespace(idx=0, candidate=task.candidate),
                list(task.candidate.prefix.node_ids),
                model_seed=seed,
            )

        specs.append(
            FreshFinalCandidate(
                task.proposal_id, effective_final_seed_v1(payload["final_seed"], task.proposal_id), factory
            )
        )
    train = train_small_group_cuda if str(device).startswith("cuda") else train_small_group_cpu
    with eval_timer() as timer:
        with collection_scope(
            config.get("run_telemetry_v1", False),
            journal_dir=config.get("run_telemetry_journal_dir"),
            timing_profile=config.get("timing_profile"),
            instance_ids=[t.proposal_id for t in tasks],
            scope_id="final-joint:" + ":".join((t.proposal_id for t in tasks)),
            stage="final",
            worker_id=config.get("worker_id", 0),
            device=device,
            fidelity="full",
            includes_model_construction=True,
        ) as trace:
            result = train(
                specs,
                dataset,
                num_epochs=config["num_epochs"],
                batch_size=config["batch_size"],
                fan_out=config["fan_out"],
                lr=config["lr"],
                weight_decay=config["weight_decay"],
                eval_streaming=config.get("eval_streaming"),
                numerical_failure_protocol=config.get("numerical_failure_protocol"),
                run_telemetry=trace,
                worker_id=config.get("worker_id", 0),
            )
    by_id = {r.proposal_id: r for r in result.candidates}
    failures = {r["instance"]: r for r in result.failures}
    rows = []
    for task in tasks:
        seed = effective_final_seed_v1(payload["final_seed"], task.proposal_id)
        row = {
            "proposal_id": task.proposal_id,
            "effective_seed": seed,
            "checkpoint_identity": final_checkpoint_identity_v1(
                protocol="validation_only_fresh_v1", proposal_id=task.proposal_id, effective_seed=seed
            ),
            "input_sha256": payload["input_sha256"],
            "training_spec_sha256": training_spec_digest(
                task, payload["final_seed"], config, payload["execution_determinism_mode"]
            ),
        }
        if task.proposal_id in failures:
            row.update(terminal_status="numerical_failure", numerical_failure=failures[task.proposal_id])
        else:
            trained = by_id[task.proposal_id]
            state = {k: v.detach().cpu().clone() for k, v in trained.model.state_dict().items()}
            row.update(state=state, state_sha256=state_digest(state), validation_accuracy=trained.validation_accuracy)
        if trace is not None:
            row["run_telemetry"] = trace.for_instance(task.proposal_id)
        verify_candidate(row, task, payload["final_seed"], config, payload["execution_determinism_mode"])
        rows.append(row)
    return {
        "rows": rows,
        "eval_seconds": timer.seconds if timer.observation is not None else None,
        "eval_timing": timer.observation,
    }
