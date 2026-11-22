from __future__ import annotations
import argparse
import dataclasses
import json
from pathlib import Path
from swiftgnas.config import CONFIG_DIR, load_config


def parser():
    result = argparse.ArgumentParser(prog="swiftgnas", description="Run the SwiftGNAS architecture-search system")
    result.add_argument("--config", type=Path, default=CONFIG_DIR / "swiftgnas.yaml")
    result.add_argument("--dataset")
    result.add_argument("--dataset-root", type=Path)
    result.add_argument("--device", choices=["auto", "cpu", "cuda"])
    result.add_argument("--workers", type=int)
    result.add_argument("--output", type=Path)
    result.add_argument("--check-config", action="store_true")
    return result


def run(config, *, dataset=None, registry=None, system="SwiftGNAS"):
    import torch
    from swiftgnas.execution.runtime.canonical_reference import (
        enable_execution_determinism_v1,
    )
    from swiftgnas.runtime.pipeline.arms import ARM_PRESETS
    from swiftgnas.runtime.pipeline.record import CandidateScores
    from swiftgnas.runtime.pipeline.pipeline_logging import PipelineLogger
    from swiftgnas.runtime.pipeline.pipeline_timing import PipelineTimer
    from swiftgnas.runtime.candidates import _generate_candidates
    from swiftgnas.runtime.runner import (
        _load_runtime_assets,
        _resolve_device,
        _run_single_arm,
    )

    enable_execution_determinism_v1(config.execution_determinism_mode)
    if config.torch_seed is not None:
        torch.manual_seed(config.torch_seed)
    device = _resolve_device(config.device)
    if device.startswith("cuda") and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.startswith("cuda") and config.gpu_count > 1 and not config.use_arch_proxy_backend:
        raise ValueError("Multiple CUDA workers require use_arch_proxy_backend=true in the configuration")
    if dataset is None or registry is None:
        registry, dataset = _load_runtime_assets(config, device="cpu" if config.use_arch_proxy_backend else device)
    output = Path(config.output_dir or "outputs/" + system.lower()).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    from swiftgnas.runtime.pipeline.factory import load_dag_template
    from swiftgnas.execution.runtime.domains import ensure_domain_registered

    ensure_domain_registered(load_dag_template(config.dag_template, config=config).domain)
    records = _generate_candidates(config, registry=registry, dataset=dataset, device=device)
    scores = {r.idx: CandidateScores() for r in records}
    timer = PipelineTimer()
    with PipelineLogger(output, config) as logger:
        result = _run_single_arm(
            records,
            scores,
            config,
            ARM_PRESETS["RL_search"],
            {},
            timer,
            logger,
            dataset=dataset,
            registry=registry,
            device=device,
        )
        from swiftgnas.runtime.pipeline.pipeline_logging import _to_json_safe
        from swiftgnas.app.cli.sealed_validator import _drop_sealed_output_keys

        payload = _to_json_safe(result)
        if config.validation_only_seal:
            _drop_sealed_output_keys(payload)
        logger.log_arm(payload)
        logger.write_result({"system": system, "dataset": config.dataset, "result": payload})
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    config = load_config(
        args.config,
        dataset=args.dataset,
        device=args.device,
        workers=args.workers,
        dataset_root=args.dataset_root,
        output=args.output,
    )
    if args.check_config:
        print(json.dumps(dataclasses.asdict(config), default=str, indent=2))
        return 0
    result = run(config)
    print(
        json.dumps(
            {
                "validation_accuracy": result.top1_val,
                "wall_seconds": result.total_time_seconds,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
