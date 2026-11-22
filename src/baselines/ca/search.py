from __future__ import annotations
import time, math, os, json
from typing import Dict, Any, List, Optional, Tuple
from baselines.native.baseline.components.backends.ca_backends import CABackends
from baselines.native.baseline.components.searchers.rl_searcher import RLBalancedSearcher
from baselines.native.utils.logger import GraphNASLogger
from baselines.native.core.ca_sampling import COUNTERS, TRAVERSAL, parse_sampling_protocol, validate_traversal_training

_CA_WORKER_TIME_FIELDS = (
    "model_migration",
    "sampling",
    "data_transfer",
    "forward",
    "backward",
    "optimizer_step",
    "state_export",
)


def _ca_timing_diagnostic(timing_stats, num_workers):
    worker_seconds = math.fsum((timing_stats.get(key, 0.0) for key in _CA_WORKER_TIME_FIELDS))
    return {
        "worker_seconds": worker_seconds,
        "worker_mean_seconds": worker_seconds / num_workers if num_workers > 0 else None,
        "driver_sync_seconds": timing_stats.get("sync_time", 0.0),
    }


def run_single_architecture_experiment(
    ca_backends: CABackends,
    arch_spec: Dict[str, Any],
    arch_name: str,
    config: Dict[str, Any],
    logger: GraphNASLogger,
    arch_index: int = 0,
    evaluation_round: int = 1,
) -> Dict[str, Any]:
    logger.logger.info(f"=" * 50)
    logger.logger.info(f"开始测试架构: {arch_name}")
    logger.logger.info(f"架构规格: {arch_spec}")
    training_config = config["training"]
    epochs_per_round = training_config.get("epochs_per_round", 5)
    num_rounds = training_config.get("num_rounds", 2)
    batch_size = training_config.get("batch_size")
    steps_per_epoch = training_config.get("steps_per_epoch")
    results = {
        "architecture_name": arch_name,
        "architecture_spec": arch_spec,
        "architecture_index": arch_index,
        "training_history": [],
        "best_accuracy": 0.0,
        "best_round": evaluation_round,
        "total_training_time": 0.0,
        "converged": True,
        "timing_stats": {
            "model_migration": 0.0,
            "sampling": 0.0,
            "data_transfer": 0.0,
            "forward": 0.0,
            "backward": 0.0,
            "optimizer_step": 0.0,
            "sync_time": 0.0,
            "state_export": 0.0,
            "exposure_seed_nodes": 0.0,
            "exposure_steps": 0.0,
        },
    }
    sampling_protocol = parse_sampling_protocol(config.get("ca_backends", {}))
    sampling_candidate = None
    if sampling_protocol == TRAVERSAL:
        import uuid

        validate_traversal_training(epochs_per_round, batch_size, steps_per_epoch)
        sampling_candidate = f"{arch_name}:{uuid.uuid4().hex}"
        results["timing_stats"].update({key: 0.0 for key in COUNTERS})
        results["sampling_protocol"] = sampling_protocol
    model_state = None
    best_accuracy = 0.0
    start_time = time.perf_counter()
    accumulated_time = 0.0
    for round_num in range(1, num_rounds + 1):
        logger.logger.info(f"\n--- 第 {round_num}/{num_rounds} 轮训练 ---")
        round_train_done = False
        try:
            train_start_time = time.perf_counter()
            model_state, avg_loss, timing_stats = ca_backends.train_epoch(
                arch_spec=arch_spec,
                model_state=model_state,
                epochs=epochs_per_round,
                batch_size=batch_size,
                steps_per_epoch=steps_per_epoch,
                **{"candidate_id": sampling_candidate, "epoch_offset": (round_num - 1) * epochs_per_round}
                if sampling_candidate is not None
                else {},
            )
            train_time = time.perf_counter() - train_start_time
            accumulated_time += train_time
            round_train_done = True
            for key in results["timing_stats"]:
                if key in timing_stats:
                    results["timing_stats"][key] += timing_stats[key]
            eval_start_time = time.perf_counter()
            evaluation_result = ca_backends.evaluate_model(arch_spec, model_state)
            accuracy = evaluation_result.get("global_accuracy", 0.0)
            evaluation_successful = evaluation_result.get("evaluation_successful", True)
            eval_time = time.perf_counter() - eval_start_time
            if round_num == 1 or accuracy > best_accuracy:
                best_accuracy = accuracy
                results["best_accuracy"] = best_accuracy
                logger.logger.info(f"🎉 发现更好结果! 最佳准确率: {best_accuracy:.4f}")
            round_result = {
                "round": round_num,
                "loss": avg_loss,
                "accuracy": accuracy,
                "evaluation": evaluation_result,
                "train_time": train_time,
                "eval_time": eval_time,
                "accumulated_time": accumulated_time,
                "best_accuracy_so_far": best_accuracy,
            }
            results["training_history"].append(round_result)
            if not evaluation_successful:
                logger.logger.warning(f"轮次 {round_num} 评估未成功，使用准确率 0.0; 详情: {evaluation_result}")
            logger.logger.info(
                f"轮次 {round_num} 完成 - 损失: {avg_loss:.4f}, 准确率: {accuracy:.4f}, 训练耗时: {train_time:.2f}s, 评估耗时: {eval_time:.2f}s, 累计时间: {accumulated_time:.2f}s, 历史最优: {best_accuracy:.4f}"
            )
        except Exception as e:
            from baselines.native.core.instance_ledger import numerical_failure_detail as _nf_detail

            _detail = _nf_detail(e) if getattr(ca_backends, "numerical_failure_protocol", None) else None
            if _detail is not None:
                if not round_train_done:
                    _partial = _detail.get("partial_timing") or {}
                    for key in results["timing_stats"]:
                        if key in _partial:
                            results["timing_stats"][key] += float(_partial[key])
                    accumulated_time += time.perf_counter() - train_start_time
                results["numerical_failure"] = {
                    "numerical_failure_protocol": ca_backends.numerical_failure_protocol,
                    "kind": _detail.get("kind"),
                    "instance": arch_name,
                    "phase": "search",
                    "worker_ids": list(_detail.get("worker_ids") or []),
                    "location": f"round{round_num}:{_detail.get('location')}",
                    "completed_batches": int(results["timing_stats"]["exposure_steps"]),
                    "seed_exposures": int(results["timing_stats"]["exposure_seed_nodes"]),
                    "elapsed_seconds": float(accumulated_time),
                    "worker_failures": _detail.get("worker_failures", []),
                }
                results["terminal_status"] = "numerical_failure"
                results["converged"] = False
                results["best_accuracy"] = None
                model_state = None
                logger.logger.warning(
                    f"候选 {arch_name} 数值失败终态（第 {round_num} 轮）: {results['numerical_failure']}"
                )
                break
            if getattr(ca_backends, "numerical_failure_protocol", None):
                raise
            logger.logger.error(f"第 {round_num} 轮训练出错: {e}")
            import traceback

            traceback.print_exc()
            results["training_error"] = f"{type(e).__name__}: {e}"
            results["converged"] = False
            break
    total_time = time.perf_counter() - start_time
    results["total_training_time"] = total_time
    logger.logger.info(f"\n🏁 架构 {arch_name} 训练完成!")
    results["final_state"] = model_state
    if results.get("terminal_status") == "numerical_failure":
        logger.logger.info("最佳准确率: 无（数值失败终态）")
    else:
        logger.logger.info(f"最佳准确率: {results['best_accuracy']:.4f} (第 {results['best_round']} 轮)")
    logger.logger.info(f"总训练时间: {total_time:.2f} 秒")
    logger.logger.info(f"是否收敛: {('是' if results['converged'] else '否')}")
    timing_stats = results["timing_stats"]
    num_workers = getattr(ca_backends, "num_workers", 1) or 1
    diagnostic = _ca_timing_diagnostic(timing_stats, num_workers)
    worker_total = diagnostic["worker_seconds"]
    logger.logger.info("\n⏱️  详细时间分析（host跨度非互斥，不等于CPU忙碌或端到端wall）:")
    logger.logger.info(f"  Worker累计host计时: {worker_total:.2f}s")
    logger.logger.info(
        f"  平均Worker累计host计时（非wall）: {diagnostic['worker_mean_seconds']:.2f}s (Workers={num_workers})"
    )
    logger.logger.info(f"  Driver同步wall单列: {diagnostic['driver_sync_seconds']:.2f}s (Ray通信 + 参数聚合)")
    logger.logger.info(f"  候选调用wall（含原生评分）: {total_time:.2f}s")
    if worker_total > 0:
        logger.logger.info("  已记录Worker host跨度分解（占累计跨度，非wall比例）:")
        for key, label in (
            ("model_migration", "模型迁移"),
            ("sampling", "数据采样"),
            ("data_transfer", "数据传输"),
            ("forward", "前向传播"),
            ("backward", "反向传播"),
            ("optimizer_step", "参数更新"),
            ("state_export", "状态导出"),
        ):
            seconds = timing_stats.get(key, 0.0)
            logger.logger.info(
                f"    ├─ {label}: {seconds:.4f}s ({seconds / worker_total * 100:.1f}% of Worker host累计)"
            )
    return results


def sample_architectures_for_experiment(
    config: Dict[str, Any],
    logger: GraphNASLogger,
    searcher: Optional[RLBalancedSearcher] = None,
    num_samples: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Optional[RLBalancedSearcher]]:
    ca_backends_config = config.get("ca_backends", {})
    sampler_config = ca_backends_config.get("sampler", {})
    total_samples = sampler_config.get("total_samples")
    controller_cfg = dict(sampler_config.get("controller", {}))
    if config.get("common_space_profile") is not None:
        existing_profile = controller_cfg.get("common_space_profile")
        if existing_profile not in (None, config["common_space_profile"]):
            raise ValueError("conflicting common_space_profile")
        controller_cfg["common_space_profile"] = config["common_space_profile"]
    balance_cfg = sampler_config.get("balance") if sampler_config.get("use_balancer") else None
    sampled_architectures: List[Dict[str, Any]] = []
    if total_samples:
        if searcher is None:
            seed = config.get("ca_backends", {}).get("experiment", {}).get("random_seed")
            if seed is not None:
                controller_cfg.setdefault("random_seed", seed)
            logger.logger.info(f"初始化 RLBalancedSearcher，计划采样 {total_samples} 个架构")
            searcher = RLBalancedSearcher(controller_cfg=controller_cfg, balance_cfg=balance_cfg)
        sample_count = num_samples or total_samples
        if balance_cfg and searcher.has_balancer():
            searcher.balance_controller.batch_size = sample_count
            raw_samples = searcher.generate_balanced_batch()
        else:
            raw_samples = searcher.sample_architectures(sample_count)
        raw_samples = raw_samples[:sample_count]
        for idx, sample in enumerate(raw_samples):
            arch_name = sample.get("arch_id") or f"rl_arch_{idx + 1:03d}"
            arch_spec = sample.get("arch_spec", sample)
            sampled_architectures.append({"name": arch_name, "arch_spec": arch_spec})
            logger.logger.info(f"  -> 采样架构: {arch_name}")
        return (sampled_architectures, searcher)
    logger.logger.warning("未配置 total_samples，无法进行 RL 采样")
    return (sampled_architectures, searcher)


def evaluate_architecture_batch(
    architectures: List[Dict[str, Any]],
    ca_backends: CABackends,
    config: Dict[str, Any],
    logger: GraphNASLogger,
    start_arch_index: int = 1,
    evaluation_round: int = 1,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    batch_results: List[Dict[str, Any]] = []
    rewards: Dict[str, float] = {}
    for idx, arch_info in enumerate(architectures):
        arch_name = arch_info["name"]
        arch_spec = arch_info["arch_spec"]
        current_arch_index = start_arch_index + idx
        try:
            result = run_single_architecture_experiment(
                ca_backends=ca_backends,
                arch_spec=arch_spec,
                arch_name=arch_name,
                config=config,
                logger=logger,
                arch_index=current_arch_index,
                evaluation_round=evaluation_round,
            )
            batch_results.append(result)
            if result.get("terminal_status") == "numerical_failure":
                continue
            rewards[arch_name] = result["best_accuracy"]
        except Exception as e:
            if getattr(ca_backends, "numerical_failure_protocol", None):
                raise
            logger.logger.error(f"架构 {arch_name} 测试失败: {e}")
            import traceback

            traceback.print_exc()
            rewards[arch_name] = 0.0
    return (batch_results, rewards)
