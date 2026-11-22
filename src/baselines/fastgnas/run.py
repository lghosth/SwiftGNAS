from __future__ import annotations
import math
import os
import time
from typing import Any, cast


def run(config):
    import ray
    import torch
    from baselines.native.core.controller import ControllerManager
    from baselines.native.core.dispatcher_v2 import Dispatcher
    from baselines.native.trainer.worker import TrainerWorker
    from baselines.native.data.partition import PartitionGraph

    backend, training, search = (config["fastgnas_backends"], dict(config["training"]), config["nas"])
    count = int(backend["num_workers"])
    cuda = backend["device"] == "cuda"
    if cuda and torch.cuda.device_count() < count:
        raise ValueError("Not enough CUDA devices for the requested workers")
    os.environ["SWIFTGNAS_DATA_ROOT"] = config["dataset_root"]
    torch.manual_seed(int(backend.get("seed", 5100)))
    if ray.is_initialized():
        raise RuntimeError("Start this system in a fresh process")
    ray.init(num_cpus=count * 4 + 2, num_gpus=count if cuda else 0)
    workers: list[Any] = []
    dispatcher: Any = None
    started = time.perf_counter()
    try:
        partitions = PartitionGraph.get_partitions(
            backend["dataset"], count, 2, backend.get("partition_strategy", "balanced_stratified_khop")
        )
        if len(partitions) != count:
            raise RuntimeError("Partition count differs from worker count")
        labels = [p.y for p in partitions]
        if not all(isinstance(label, torch.Tensor) for label in labels):
            raise TypeError("Partition labels must be tensors")
        training["num_classes"] = max(int(cast(torch.Tensor, label).max()) + 1 for label in labels)
        training["steps_per_epoch"] = max(
            (math.ceil(int(p.train_mask.sum()) / training["batch_size"]) for p in partitions)
        )
        for index, partition in enumerate(partitions):
            workers.append(
                TrainerWorker.options(num_gpus=1 if cuda else 0, num_cpus=4).remote(
                    worker_id=index,
                    gpu_id=index if cuda else -1,
                    data_partition=partition,
                    config=training,
                    collector_ref=None,
                )
            )
        controller = ControllerManager(
            search_strategy=search.get("search_strategy", "layer_wise"),
            num_layers=2,
            learning_rate=search.get("controller_lr", 0.00035),
            baseline_decay=search.get("controller_baseline_decay", 0.999),
            hidden_size=search.get("controller_hidden_size", 100),
            common_space_profile=config.get("common_space_profile"),
        )
        balancing = search.get("balancing_strategy", {})
        balance_controller = predictor = None
        if balancing.get("enable", False):
            from baselines.native.core.balance_controller import BalanceController
            from baselines.native.core.load_estimator import MloadPredictor

            if balancing.get("model_path"):
                predictor = MloadPredictor.load_from_file(balancing["model_path"])
            batch = 8 if count == 1 else balancing.get("batch_size", search["samples_per_round"])
            minimum = 8 if count == 1 else balancing.get("min_architectures", 3)
            balance_controller = BalanceController(
                controller_manager=controller,
                load_predictor=predictor,
                batch_size=batch,
                min_architectures=minimum,
                min_samples=balancing.get("min_samples", 3),
                max_samples=balancing.get("max_samples", 10),
                tolerance=balancing.get("tolerance", 0.1),
                num_workers=count,
                graph_info={
                    "vertices": sum((p.num_nodes for p in partitions)),
                    "edges": sum((p.num_edges for p in partitions)),
                    "avg_degree": 3.9,
                    "diameter": 10,
                },
            )
        scheduler = balancing.get("rotation_mode", "subtask") if balance_controller else "bucket"
        dispatcher = (
            cast(Any, Dispatcher)
            .options(num_cpus=0)
            .remote(
                workers,
                training,
                scheduler_type=scheduler,
                balance_controller=balance_controller,
                load_predictor=predictor,
                enable_balancing=balance_controller is not None,
            )
        )
        rows = []
        for feedback_round in range(search["num_search_rounds"]):
            proposals = (
                balance_controller.generate_balanced_architectures()
                if balance_controller
                else controller.sample_architectures(search["samples_per_round"])
            )
            ray.get(dispatcher.submit_architectures.remote(proposals))
            result = ray.get(
                dispatcher.run_training.remote(
                    num_rounds=training.get("num_rounds", 1),
                    epochs_per_round=training["epochs_per_round"],
                    enable_global_evaluation=search.get("enable_global_evaluation", True),
                )
            )
            rewards = result.get("final_accuracies", {})
            failures = result.get("failed_candidates", {})
            planned = {p["arch_id"] for p in proposals}
            if planned - set(rewards) - set(failures):
                raise RuntimeError("A proposal has neither a score nor an explicit failure")
            if any((not math.isfinite(float(v)) for v in rewards.values())):
                raise RuntimeError("Non-finite reward")
            controller.train_step(rewards)
            rows.append({"round": feedback_round + 1, "proposals": proposals, "rewards": rewards, "failures": failures})
        return {"system": "FG", "rounds": rows, "wall_seconds": time.perf_counter() - started}
    finally:
        if dispatcher is not None:
            ray.kill(dispatcher)
        for worker in workers:
            ray.kill(worker)
        ray.shutdown()
