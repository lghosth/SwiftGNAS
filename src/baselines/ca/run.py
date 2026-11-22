from __future__ import annotations
import math
import os
import time


def run(config, output):
    import torch
    from baselines.native.baseline.components.backends.ca_backends import CABackends
    from baselines.native.utils.logger import GraphNASLogger
    from baselines.ca.search import sample_architectures_for_experiment, evaluate_architecture_batch

    backend_config = config["ca_backends"]
    if backend_config["device"] == "cuda" and torch.cuda.device_count() < backend_config["num_workers"]:
        raise ValueError("Not enough CUDA devices for the requested workers")
    os.environ["SWIFTGNAS_DATA_ROOT"] = config["dataset_root"]
    torch.manual_seed(int(backend_config.get("experiment", {}).get("random_seed", 5100)))
    logger = GraphNASLogger(name="ca", log_dir=str(output), log_level="INFO")
    backend = CABackends({**backend_config, "training": config["training"]})
    started = time.perf_counter()
    rows = []
    searcher = None
    planned = int(backend_config["sampler"]["total_samples"])
    rounds = int(backend_config["sampler"].get("feedback_rounds", 5))
    finished = 0
    try:
        backend.setup_distributed_training()
        if len(backend.workers) != backend_config["num_workers"]:
            raise RuntimeError("Actual worker count differs from configuration")
        for feedback_round in range(rounds):
            count = min(math.ceil(planned / rounds), planned - finished)
            if count == 0:
                break
            proposals, searcher = sample_architectures_for_experiment(config, logger, searcher, count)
            if len(proposals) != count:
                raise RuntimeError("Sampler returned an incomplete proposal batch")
            results, rewards = evaluate_architecture_batch(
                proposals, backend, config, logger, start_arch_index=finished + 1, evaluation_round=feedback_round + 1
            )
            if any((not math.isfinite(float(value)) for value in rewards.values())):
                raise RuntimeError("Non-finite reward")
            if searcher is None:
                raise RuntimeError("Search controller was not initialized")
            searcher.update_rewards(rewards, default_reward=0.0)
            rows.extend(results)
            finished += len(results)
        if finished != planned:
            raise RuntimeError("Search did not complete all planned proposals")
        return {"system": "CA", "candidates": rows, "wall_seconds": time.perf_counter() - started}
    finally:
        backend.shutdown()
