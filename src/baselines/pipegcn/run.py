from __future__ import annotations
import time


def run(config, *, graph=None):
    import torch
    from baselines.native.baseline.pipegcn.backends.pipegcn_backend import PipeGCNBackendV2
    from baselines.native.baseline.components.searchers.rl_searcher import RLBalancedSearcher

    options = {**config["pipegcn_backends"], **config["training"]}
    if graph is None:
        from swiftgnas.datasets import load_search_dataset

        data = load_search_dataset(str(options["dataset"]), root=config["dataset_root"])
        graph = {key: getattr(data, key) for key in ["x", "edge_index", "train_mask", "val_mask", "test_mask"]}
        graph["y"] = data.labels
        graph["num_nodes"] = int(data.x.size(0))
        options["num_classes"] = int(data.num_classes)
    if options["device"] == "cuda" and torch.cuda.device_count() < options["num_workers"]:
        raise ValueError("Not enough CUDA devices for the requested workers")
    seed = int(options.get("seed_base", 5100))
    searcher = RLBalancedSearcher(
        controller_cfg={"random_seed": seed, "common_space_profile": config.get("common_space_profile")}
    )
    proposals = searcher.sample_architectures(config["search"]["proposals"])
    backend = PipeGCNBackendV2(options, graph=graph, use_ray=True)
    rows = []
    rewards = {}
    started = time.perf_counter()
    try:
        backend.setup()
        for index, proposal in enumerate(proposals, 1):
            result = backend.run_candidate(
                f"candidate-{index:06d}", proposal["arch_spec"], options["epochs"], init_seed=seed + index * 97
            )
            if result["status"] == "trained":
                evaluation = backend.evaluate_full_val(proposal["arch_spec"], result["final_state"])
                rewards[proposal["arch_id"]] = evaluation["accuracy"]
                result["eval"] = evaluation
            row = {key: value for key, value in result.items() if key not in {"final_state", "epoch_records"}}
            rows.append(row)
        searcher.update_rewards(rewards)
        return {"system": "PG", "candidates": rows, "wall_seconds": time.perf_counter() - started}
    finally:
        backend.shutdown()
