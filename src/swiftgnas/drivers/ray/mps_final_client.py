from __future__ import annotations
import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def _prepare_dataset(dataset: Any, config: dict[str, Any], device: str) -> Any:
    from dataclasses import replace
    from swiftgnas.datasets.simple import SimpleGraphDataset

    if (
        not config.get("batch_size")
        or not config.get("fan_out")
        or config.get("eval_device") != "cpu"
        or (not isinstance(dataset, SimpleGraphDataset))
    ):
        return dataset.to(device)
    for field in ("edge_index", "train_mask", "val_mask", "test_mask"):
        if getattr(dataset, field).device.type != "cpu":
            raise ValueError(f"partial F residency requires payload {field} on CPU")
    return replace(dataset, x=dataset.x.to(device), labels=dataset.labels.to(device))


def execute(payload: dict[str, Any], index: int, *, device: str = "cuda:0") -> dict[str, Any]:
    from swiftgnas.drivers.ray.arch_proxy_worker import ArchProxyWorkerCore
    from swiftgnas.drivers.ray.mps_final_protocol import state_digest, training_spec_digest, verify_candidate
    from swiftgnas.execution.eval_streaming import (
        evaluation_streaming_kwargs,
        streaming_inference_receipt,
        training_streaming_kwargs,
    )
    from swiftgnas.execution.numerical_failure import (
        CandidateNumericalFailure,
        normalize_failure_detail,
        normalize_numerical_failure_protocol,
    )
    from swiftgnas.execution.runtime.canonical_reference import enable_execution_determinism_v1
    from swiftgnas.execution.runtime.domains import ensure_domain_registered
    from swiftgnas.execution.trainers.eval_timing import eval_timer
    from swiftgnas.execution.trainers.kernels import _eval_val_test, train_standalone
    from swiftgnas.execution.trainers.run_telemetry import collection_scope
    from swiftgnas.ir.registry import load_registry
    from swiftgnas.runtime.method.paper_runtime import effective_final_seed_v1, final_checkpoint_identity_v1

    config = payload["config"]
    enable_execution_determinism_v1(payload["execution_determinism_mode"])
    dataset = _prepare_dataset(payload["dataset"], config, device)
    ensure_domain_registered(dataset.domain)
    task = payload["tasks"][index]
    seed = effective_final_seed_v1(payload["final_seed"], task.proposal_id)
    context = SimpleNamespace(dataset=dataset, _registry=load_registry(), device=device, _torch_seed_base=seed)
    record = SimpleNamespace(idx=0, candidate=task.candidate)
    model = ArchProxyWorkerCore._build_model(context, record, list(task.candidate.prefix.node_ids), model_seed=seed)
    checkpoint_id = final_checkpoint_identity_v1(
        protocol="validation_only_fresh_v1" if config.get("validation_only_seal", False) else "independent_fresh_v1",
        proposal_id=task.proposal_id,
        effective_seed=seed,
    )
    endpoint = payload.get("endpoint")
    if endpoint is not None:
        verify_candidate(endpoint, task, payload["final_seed"], config, payload["execution_determinism_mode"])
        model.load_state_dict(endpoint["state"], strict=True)
        restored = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        if state_digest(restored) != endpoint["state_sha256"]:
            raise ValueError("restored champion differs from retained F checkpoint")
        endpoint_roles = config.get("champion_endpoint_roles", "val_and_test")
        if endpoint_roles == "val_only":
            with eval_timer() as timer:
                val, test = _eval_val_test(
                    model,
                    dataset,
                    evaluation_roles="val_only",
                    eval_device=config.get("eval_device"),
                    **evaluation_streaming_kwargs(config.get("eval_streaming")),
                )
            if test is not None:
                raise ValueError("val-only champion endpoint read test accuracy")
            return {
                "schema": "RetainedFinalChampionEvaluationV1",
                "proposal_id": task.proposal_id,
                "checkpoint_identity": checkpoint_id,
                "state_sha256": endpoint["state_sha256"],
                "validation_accuracy": val,
                "eval_seconds": timer.seconds,
                "eval_timing": timer.observation,
                "input_sha256": payload["input_sha256"],
                "endpoint_roles": "val_only",
                **streaming_inference_receipt(config.get("eval_streaming")),
            }
        if endpoint_roles != "val_and_test":
            raise ValueError(f"unknown champion endpoint roles {endpoint_roles!r}")
        with eval_timer() as timer:
            val, test = _eval_val_test(
                model,
                dataset,
                evaluation_roles="val_and_test",
                eval_device=config.get("eval_device"),
                **evaluation_streaming_kwargs(config.get("eval_streaming")),
            )
        if test is None:
            raise ValueError("champion endpoint returned no test accuracy")
        return {
            "schema": "RetainedFinalChampionEvaluationV1",
            "proposal_id": task.proposal_id,
            "checkpoint_identity": checkpoint_id,
            "state_sha256": endpoint["state_sha256"],
            "validation_accuracy": val,
            "test_accuracy": test,
            "eval_seconds": timer.seconds,
            "eval_timing": timer.observation,
            "input_sha256": payload["input_sha256"],
            "endpoint_roles": "val_and_test",
            **streaming_inference_receipt(config.get("eval_streaming")),
        }
    failure_protocol = normalize_numerical_failure_protocol(config.get("numerical_failure_protocol"))
    failed = None
    with eval_timer() as timer:
        try:
            with collection_scope(
                config.get("run_telemetry_v1", False),
                journal_dir=config.get("run_telemetry_journal_dir"),
                timing_profile=config.get("timing_profile"),
                instance_ids=[task.proposal_id],
                scope_id=f"final:{task.proposal_id}",
                stage="final",
                worker_id=config.get("worker_id", 0),
                device=device,
                fidelity="full",
            ) as trace:
                val, test = train_standalone(
                    model,
                    dataset,
                    num_epochs=int(config["num_epochs"]),
                    lr=float(config["lr"]),
                    weight_decay=float(config["weight_decay"]),
                    batch_size=config.get("batch_size"),
                    fan_out=config.get("fan_out"),
                    seed=seed,
                    device=device,
                    evaluation_roles=config["evaluation_roles"],
                    eval_device=config.get("eval_device"),
                    **training_streaming_kwargs(config.get("eval_streaming")),
                    **{"run_telemetry": trace} if trace is not None else {},
                )
        except CandidateNumericalFailure as exc:
            if failure_protocol is None:
                raise
            failed = normalize_failure_detail(
                {**exc.detail, "instance": task.proposal_id, "phase": "final", "worker_id": config.get("worker_id", 0)}
            )
    telemetry = trace.for_instance(task.proposal_id) if trace is not None else None
    if failed is not None:
        result = {
            "proposal_id": task.proposal_id,
            "effective_seed": seed,
            "checkpoint_identity": checkpoint_id,
            "terminal_status": "numerical_failure",
            "numerical_failure": failed,
            "eval_seconds": timer.seconds if timer.observation is not None else None,
            "eval_timing": timer.observation,
            "input_sha256": payload["input_sha256"],
            "training_spec_sha256": training_spec_digest(
                task, payload["final_seed"], config, payload["execution_determinism_mode"]
            ),
            **({"run_telemetry": telemetry} if telemetry is not None else {}),
        }
        verify_candidate(result, task, payload["final_seed"], config, payload["execution_determinism_mode"])
        return result
    state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    result = {
        "proposal_id": task.proposal_id,
        "effective_seed": seed,
        "checkpoint_identity": checkpoint_id,
        "state": state,
        "state_sha256": state_digest(state),
        "validation_accuracy": val,
        "eval_seconds": timer.seconds if timer.observation is not None else None,
        "eval_timing": timer.observation,
        "input_sha256": payload["input_sha256"],
        **({"run_telemetry": telemetry} if telemetry is not None else {}),
    }
    if not config.get("validation_only_seal", False):
        result["test_accuracy"] = test
    elif test is not None:
        raise ValueError("sealed training read test accuracy")
    result["training_spec_sha256"] = training_spec_digest(
        task, payload["final_seed"], config, payload["execution_determinism_mode"]
    )
    verify_candidate(result, task, payload["final_seed"], config, payload["execution_determinism_mode"])
    return result


if __name__ == "__main__":
    import torch
    from swiftgnas.drivers.ray.mps_final_protocol import load_request

    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("MPS client CUDA was initialized before payload setup")
    payload = load_request(args.payload, args.sha)
    result = execute(payload, args.index)
    torch.save(result, args.out)
