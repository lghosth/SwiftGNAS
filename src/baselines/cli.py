from __future__ import annotations
import argparse
import json
from pathlib import Path
from swiftgnas.config import CONFIG_DIR


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="swiftgnas-baseline",
        description="Run AP, FG, CA or PG architecture-search systems",
    )
    parser.add_argument("system", choices=["ap", "fastgnas", "ca", "pipegcn"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args(argv)
    path = args.config or CONFIG_DIR / "baselines" / (args.system + ".yaml")
    if args.system == "ap":
        from swiftgnas.config import load_config

        config = load_config(
            path,
            dataset=args.dataset,
            device=args.device,
            workers=args.workers,
            dataset_root=args.dataset_root,
            output=args.output,
        )
        if not config._online_full_train_flow:
            raise ValueError("AP requires the full_train_baseline fidelity configuration")
        if args.check_config:
            import dataclasses

            print(json.dumps(dataclasses.asdict(config), default=str, indent=2))
            return 0
        from swiftgnas.cli import run

        result = run(config, system="AP")
        print(
            json.dumps(
                {
                    "validation_accuracy": result.top1_val,
                    "wall_seconds": result.total_time_seconds,
                }
            )
        )
        return 0
    from baselines.common.config import load_config

    config = load_config(
        args.system,
        path,
        dataset=args.dataset,
        device=args.device,
        workers=args.workers,
        dataset_root=args.dataset_root,
    )
    if args.check_config:
        print(json.dumps(config, indent=2))
        return 0
    output = Path(args.output or "outputs/" + args.system).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if args.system == "fastgnas":
        from baselines.fastgnas.run import run

        result = run(config)
    elif args.system == "ca":
        from baselines.ca.run import run

        result = run(config, output)
    else:
        from baselines.pipegcn.run import run

        result = run(config)
    from swiftgnas.runtime.pipeline.pipeline_logging import _to_json_safe

    with (output / "result.json").open("x") as stream:
        json.dump(_to_json_safe(result), stream, indent=2)
    print(json.dumps({"system": args.system, "wall_seconds": result["wall_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
