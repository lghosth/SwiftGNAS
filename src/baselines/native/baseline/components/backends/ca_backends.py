import os
import sys
import torch
import torch.nn.functional as F
from typing import Dict, Any, List, Tuple, Optional
import ray
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.sampler import NeighborSampler
from baselines.native.core.neighbor_loader_lifecycle import NeighborSamplerCache, close_neighbor_loader

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from baselines.native.data.partition import PartitionGraph
from baselines.native.trainer.builder import ModelBuilder
from baselines.native.utils.logger import GraphNASLogger
from baselines.native.core.timing_profile import (
    call as native_call,
    scope as native_scope,
    boundary as profile_boundary,
)
from baselines.native.core.ca_sampling import (
    COUNTERS,
    TRAVERSAL,
    parse_sampling_protocol,
    traversal_workload,
    validate_traversal_training,
)
from baselines.native.core.instance_ledger import (
    NON_FINITE_LOGITS,
    NON_FINITE_LOSS,
    NON_FINITE_STATE,
    CandidateNumericalFailure,
    numerical_failure_detail,
    parse_numerical_failure_protocol,
)

STATE_TRANSPORT_NATIVE_V1 = "native_v1"
STATE_TRANSPORT_CPU_V1 = "cpu_v1"
STATE_TRANSPORT_MODES = (STATE_TRANSPORT_NATIVE_V1, STATE_TRANSPORT_CPU_V1)


def parse_state_transport_mode(config: Dict[str, Any]) -> str:
    mode = (config or {}).get("state_transport_mode", STATE_TRANSPORT_NATIVE_V1)
    if mode not in STATE_TRANSPORT_MODES:
        raise ValueError(f"state_transport_mode 必须是 {STATE_TRANSPORT_MODES} 之一，实收: {mode!r}")
    return mode


def state_to_cpu_copy(model_state: Optional[Dict]) -> Optional[Dict]:
    if model_state is None:
        return None
    copied: Dict[str, Any] = {}
    for key, value in model_state.items():
        if isinstance(value, torch.Tensor):
            copied[key] = value.detach().to("cpu").clone()
        else:
            copied[key] = value
    return copied


def assert_cpu_state(model_state: Dict, context: str) -> None:
    for key, value in (model_state or {}).items():
        if isinstance(value, torch.Tensor) and value.device.type != "cpu":
            raise RuntimeError(
                f"{context}: state[{key!r}] 不在 CPU（实收 device={value.device}）；cpu_v1 禁止跨 actor 边界传输非 CPU 张量"
            )


def assert_finite_state(model_state: Dict, context: str) -> None:
    for key, value in (model_state or {}).items():
        if isinstance(value, torch.Tensor) and value.is_floating_point() and (not bool(torch.isfinite(value).all())):
            raise RuntimeError(f"{context}: state[{key!r}] 含 NaN/Inf")


def nonfinite_state_keys(model_state: Optional[Dict]) -> List[str]:
    return [
        key
        for key, value in (model_state or {}).items()
        if isinstance(value, torch.Tensor) and value.is_floating_point() and (not bool(torch.isfinite(value).all()))
    ]


def _collect_worker_outcomes(futures: List[Any]) -> List[Tuple[bool, Any]]:
    outcomes: List[Tuple[bool, Any]] = []
    for future in futures:
        try:
            outcomes.append((True, ray.get(future)))
        except Exception as exc:
            outcomes.append((False, exc))
    return outcomes


def classify_worker_failures(outcomes: List[Tuple[bool, Any]]) -> Optional[List[Dict[str, Any]]]:
    failures = [value for ok, value in outcomes if not ok]
    if not failures:
        return None
    details = []
    for exc in failures:
        detail = numerical_failure_detail(exc)
        if detail is None:
            raise exc
        details.append(detail)
    return details


def _shield_driver_cuda_rng(mode: str):
    import contextlib

    if mode != STATE_TRANSPORT_CPU_V1:
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def _shield():
        orig_get = torch.cuda.get_rng_state
        orig_set = torch.cuda.set_rng_state
        torch.cuda.get_rng_state = lambda *args, **kwargs: None
        torch.cuda.set_rng_state = lambda *args, **kwargs: None
        try:
            yield
        finally:
            torch.cuda.get_rng_state = orig_get
            torch.cuda.set_rng_state = orig_set

    return _shield()


def validate_states_for_cpu_sync(model_states: List[Dict]) -> None:
    if not model_states:
        raise ValueError("cpu_v1 聚合拒绝空 state 列表")
    reference = model_states[0]
    reference_keys = list(reference.keys())
    for index, state in enumerate(model_states):
        assert_cpu_state(state, context=f"cpu_v1 接收 worker[{index}] state")
        if list(state.keys()) != reference_keys:
            raise RuntimeError(
                f"cpu_v1 接收 worker[{index}] state 键集不一致: 预期 {reference_keys}，实收 {list(state.keys())}"
            )
        for key, value in state.items():
            ref_value = reference[key]
            if isinstance(value, torch.Tensor) or isinstance(ref_value, torch.Tensor):
                if not (isinstance(value, torch.Tensor) and isinstance(ref_value, torch.Tensor)):
                    raise RuntimeError(f"cpu_v1 state[{key!r}] 张量/非张量类型不一致")
                if value.shape != ref_value.shape:
                    raise RuntimeError(
                        f"cpu_v1 state[{key!r}] shape 不一致: 预期 {tuple(ref_value.shape)}，实收 {tuple(value.shape)}"
                    )
                if value.dtype != ref_value.dtype:
                    raise RuntimeError(
                        f"cpu_v1 state[{key!r}] dtype 不一致: 预期 {ref_value.dtype}，实收 {value.dtype}"
                    )
                if not value.is_floating_point():
                    raise RuntimeError(
                        f"cpu_v1 state[{key!r}] dtype={value.dtype} 非浮点；当前仅支持浮点参数的等权平均，不引入新的 buffer 平均规则"
                    )
    for index, state in enumerate(model_states):
        assert_finite_state(state, context=f"cpu_v1 接收 worker[{index}] state")


@ray.remote(num_gpus=1)
class RayWorker:
    def __init__(self, worker_id: int, data_partition: Data, device: torch.device, config: Dict[str, Any]):
        self.worker_id = worker_id
        self.device = device
        self.config = config
        self.logger = GraphNASLogger(name=f"simple_worker_{worker_id}")
        self.state_transport_mode = parse_state_transport_mode(config)
        self.sampling_protocol = parse_sampling_protocol(config)
        self.reset_sampling_state()
        self.numerical_failure_protocol = parse_numerical_failure_protocol(config.get("numerical_failure_protocol"))
        self._inbound_updates = 0
        self._last_inbound_digest = None
        self._last_inbound_devices: List[str] = []
        fields = {}
        for name in ("edge_index", "train_mask", "val_mask", "test_mask", "eval_mask", "global_node_ids"):
            value = getattr(data_partition, name, None)
            if value is not None:
                fields[name] = value.detach().cpu().clone()
        self.data_partition_cpu = Data(num_nodes=data_partition.num_nodes, **fields)
        self.data_partition = data_partition.clone().to(device)
        self.sampling_data_cpu = Data(
            edge_index=self.data_partition_cpu.edge_index,
            num_nodes=self.data_partition_cpu.num_nodes,
            train_mask=getattr(self.data_partition_cpu, "train_mask", None),
            val_mask=getattr(self.data_partition_cpu, "val_mask", None),
            test_mask=getattr(self.data_partition_cpu, "test_mask", None),
        )
        self._sampler_cache = NeighborSamplerCache(self.sampling_data_cpu, NeighborSampler)
        self._eval_loader = None
        self.logger.logger.info(f"SimpleWorker {worker_id} 创建轻量级采样数据对象（仅边关系），与CO后端对齐")
        if hasattr(self.data_partition_cpu, "global_node_ids"):
            self.global_node_ids_cpu = self.data_partition_cpu.global_node_ids
        else:
            self.global_node_ids_cpu = None
        if hasattr(self.data_partition, "global_node_ids"):
            self.global_node_ids = self.data_partition.global_node_ids
            if hasattr(self.global_node_ids, "to"):
                self.global_node_ids = self.global_node_ids.to(device)
        else:
            self.global_node_ids = None
        self.logger.logger.info(
            f"SimpleWorker {worker_id} 初始化完成，数据分区包含 {self.data_partition.num_nodes} 个节点"
        )

    def update_training_config(self, config_updates: Dict[str, Any]) -> None:
        if not isinstance(config_updates, dict):
            return
        if "state_transport_mode" in config_updates:
            new_mode = config_updates["state_transport_mode"]
            if new_mode != self.state_transport_mode:
                raise RuntimeError(
                    f"worker {self.worker_id}: 运行中不允许切换 state_transport_mode （当前 {self.state_transport_mode}，请求 {new_mode!r}）"
                )
        if (
            "numerical_failure_protocol" in config_updates
            and config_updates["numerical_failure_protocol"] != self.numerical_failure_protocol
        ):
            raise RuntimeError(f"worker {self.worker_id}: 运行中不允许切换 numerical_failure_protocol")
        if config_updates.get("sampling_protocol", self.sampling_protocol) != self.sampling_protocol:
            raise RuntimeError("运行中不允许切换 sampling_protocol")
        if self._sampling_context is not None:
            raise RuntimeError("采样epoch内不允许更新training config")
        self.config.update(config_updates)

    def get_inbound_state_trace(self) -> Dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "inbound_updates": self._inbound_updates,
            "last_inbound_digest": self._last_inbound_digest,
            "last_inbound_devices": list(self._last_inbound_devices),
        }

    def _record_inbound_state(self, model_state: Dict) -> None:
        import hashlib

        hasher = hashlib.sha256()
        devices = set()
        for key, value in model_state.items():
            hasher.update(str(key).encode("utf-8"))
            if isinstance(value, torch.Tensor):
                hasher.update(value.detach().to("cpu").contiguous().numpy().tobytes())
                devices.add(str(value.device))
        self._inbound_updates += 1
        self._last_inbound_digest = hasher.hexdigest()
        self._last_inbound_devices = sorted(devices)

    def _resolve_neighbor_sizes(self, arch_spec: Dict[str, Any]) -> List[int]:
        layer_count = 1
        if isinstance(arch_spec, dict):
            if isinstance(arch_spec.get("layers"), list) and arch_spec["layers"]:
                layer_count = len(arch_spec["layers"])
            elif "cell_spec" in arch_spec and arch_spec.get("num_cells_to_stack"):
                layer_count = int(arch_spec.get("num_cells_to_stack", 1))
        layer_count = max(layer_count, 1)
        configured_sizes = self.config.get("neighbor_sizes")
        if configured_sizes is None:
            configured_sizes = self.config.get("fan_out")
        default_size = int(self.config.get("default_neighbor_size", 15))
        if configured_sizes is None:
            return [default_size for _ in range(layer_count)]
        if isinstance(configured_sizes, int):
            return [configured_sizes for _ in range(layer_count)]
        configured_list = list(configured_sizes)
        if not configured_list:
            return [default_size for _ in range(layer_count)]
        if len(configured_list) < layer_count:
            configured_list.extend([configured_list[-1]] * (layer_count - len(configured_list)))
        elif len(configured_list) > layer_count:
            configured_list = configured_list[:layer_count]
        return configured_list

    def _close_train_loader(self):
        self._train_iter = None
        close_neighbor_loader(getattr(self, "_train_loader", None))
        self._train_loader = None

    def _make_neighbor_loader(self, data, *, num_neighbors, **kwargs):
        if data is not self.sampling_data_cpu:
            raise RuntimeError("sampler cache graph identity changed")
        return self._sampler_cache.make_loader(NeighborLoader, num_neighbors=num_neighbors, **kwargs)

    def reset_sampling_state(self):
        self._close_train_loader()
        self._sampling_context = None
        self._sampling_signature = None
        self._sampling_batches = 0
        self._sampling_seeds = 0

    @native_scope("train_sync_step")
    def train_on_partition(
        self, arch_spec, model_state, epochs, batch_size=None, steps_per_epoch=None, sampling_context=None
    ):
        if self.sampling_protocol != TRAVERSAL:
            if sampling_context is not None:
                raise ValueError("sampling_context requires epoch_traversal_v1")
            return self._train_on_partition_impl(arch_spec, model_state, epochs, batch_size, steps_per_epoch)
        try:
            if epochs != 1 or steps_per_epoch != 1 or sampling_context is None:
                raise ValueError("traversal worker requires one sync step and explicit candidate/epoch context")
            validate_traversal_training(1, batch_size, None)
            signature = (batch_size, tuple(self._resolve_neighbor_sizes(arch_spec)), repr(arch_spec))
            count = int(self.data_partition_cpu.train_mask.sum())
            planned = traversal_workload([count], 1, batch_size)
            if sampling_context != self._sampling_context:
                if self._sampling_context is not None and self._sampling_seeds != count:
                    raise RuntimeError("cannot switch sampling context before epoch completion")
                self.reset_sampling_state()
                self._sampling_context = sampling_context
                self._sampling_signature = signature
            elif signature != self._sampling_signature:
                raise RuntimeError("sampling configuration changed within an epoch")
            if self._sampling_batches == planned["local_updates"]:
                if model_state is None:
                    raise RuntimeError("tail no-op requires an incoming synchronized state")
                if self.state_transport_mode == STATE_TRANSPORT_CPU_V1:
                    assert_cpu_state(model_state, "traversal tail no-op")
                    self._record_inbound_state(model_state)
                timing = {"exposure_seed_nodes": 0.0, "exposure_steps": 0.0, "exposure_tail_noops": 1.0}
                if self.state_transport_mode == STATE_TRANSPORT_CPU_V1:
                    import time

                    started = time.perf_counter()
                    outbound = state_to_cpu_copy(model_state)
                    timing["state_export"] = time.perf_counter() - started
                else:
                    outbound = model_state
                if outbound is None:
                    raise RuntimeError("tail no-op has no outgoing state")
                if self.numerical_failure_protocol is not None:
                    self._raise_if_nonfinite_outbound(outbound, 0, timing)
                if self.state_transport_mode == STATE_TRANSPORT_CPU_V1:
                    assert_finite_state(outbound, "traversal tail no-op")
                return (outbound, 0.0, timing)
            result = self._train_on_partition_impl(arch_spec, model_state, 1, batch_size, 1)
            if self._sampling_batches == planned["local_updates"]:
                if self._sampling_seeds != count:
                    raise RuntimeError("traversal seed count mismatch")
                iterator = self._train_iter
                if iterator is None:
                    raise RuntimeError("traversal iterator missing at epoch completion")
                try:
                    next(iterator)
                except StopIteration:
                    pass
                else:
                    raise RuntimeError("loader emitted more batches than planned")
                self._close_train_loader()
                result[2]["exposure_worker_epochs"] = 1.0
            return result
        except BaseException:
            self.reset_sampling_state()
            raise

    def _train_on_partition_impl(
        self,
        arch_spec: Dict[str, Any],
        model_state: Optional[Dict],
        epochs: int,
        batch_size: Optional[int] = None,
        steps_per_epoch: Optional[int] = None,
    ) -> Tuple[Dict, float, Dict[str, float]]:
        import time

        model_build_start = time.perf_counter()
        input_dim = self.data_partition.num_node_features
        output_dim = self.config.get("num_classes", 7)
        model = native_call(
            "SETUP",
            "model_build_and_transfer",
            lambda: ModelBuilder.build_model(arch_spec, input_dim, output_dim, self.config).to(self.device),
        )
        model_build_time = time.perf_counter() - model_build_start
        self.logger.logger.debug(f"[Worker {self.worker_id}] 模型构建耗时: {model_build_time * 1000:.2f}ms")
        if self.state_transport_mode == STATE_TRANSPORT_CPU_V1 and model_state is not None:
            assert_cpu_state(model_state, context=f"worker {self.worker_id} 入站 state（train_on_partition）")
            self._record_inbound_state(model_state)
        model_migration_time = 0.0
        if model_state is not None:
            t_migration_start = time.perf_counter()
            native_call("COMM/SYNC", "state_install", model.load_state_dict, model_state)
            t_migration_end = time.perf_counter()
            model_migration_time = t_migration_end - t_migration_start
            self.logger.logger.debug(f"[Worker {self.worker_id}] 模型迁移耗时: {model_migration_time * 1000:.2f}ms")
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.get("learning_rate", 0.01),
            weight_decay=self.config.get("weight_decay", 0.0005),
        )
        model.train()
        total_loss = 0.0
        total_steps = 0
        train_mask = self.data_partition_cpu.train_mask
        train_indices = torch.where(train_mask)[0]
        if train_indices.numel() == 0:
            if self.state_transport_mode == STATE_TRANSPORT_CPU_V1:
                raise RuntimeError(
                    f"worker {self.worker_id} cpu_v1 拒绝空训练分区：train_mask 为空，无法产生局部更新（请检查分区/掩码配置）"
                )
            self.logger.logger.warning(f"Worker {self.worker_id} 训练集为空")
            return (model.state_dict(), 0.0)
        effective_batch_size = batch_size if batch_size and batch_size > 0 else train_indices.numel()
        effective_batch_size = max(1, min(effective_batch_size, train_indices.numel()))
        neighbor_sizes = self._resolve_neighbor_sizes(arch_spec)
        timing_stats = {
            "model_build": model_build_time,
            "model_migration": model_migration_time,
            "sampling": 0.0,
            "data_transfer": 0.0,
            "forward": 0.0,
            "backward": 0.0,
            "optimizer_step": 0.0,
            "state_export": 0.0,
            "exposure_seed_nodes": 0.0,
            "exposure_steps": 0.0,
        }
        for _ in range(epochs):
            step_count = 0
            max_steps = steps_per_epoch if steps_per_epoch and steps_per_epoch > 0 else float("inf")
            while step_count < max_steps:
                t0 = time.perf_counter()
                try:
                    if self.sampling_protocol == TRAVERSAL:
                        if self._train_loader is None:
                            self._train_loader = native_call(
                                "DATA",
                                "loader_build",
                                self._make_neighbor_loader,
                                self.sampling_data_cpu,
                                num_neighbors=neighbor_sizes,
                                cuda=False,
                                input_nodes=train_mask,
                                batch_size=effective_batch_size,
                                shuffle=True,
                                drop_last=False,
                            )
                            self._train_iter = iter(self._train_loader)
                        iterator = self._train_iter
                        if iterator is None:
                            raise RuntimeError("traversal iterator missing before sampling")
                        batch_cpu = native_call("DATA", "loader_next", next, iterator, cuda=False)
                    else:
                        train_loader = native_call(
                            "DATA",
                            "loader_build",
                            self._make_neighbor_loader,
                            self.sampling_data_cpu,
                            num_neighbors=neighbor_sizes,
                            cuda=False,
                            input_nodes=train_mask,
                            batch_size=effective_batch_size,
                            shuffle=True,
                        )
                        try:
                            train_iter = iter(train_loader)
                            batch_cpu = native_call("DATA", "loader_next", next, train_iter, cuda=False)
                        finally:
                            close_neighbor_loader(train_loader)
                except StopIteration:
                    if self.sampling_protocol == TRAVERSAL:
                        raise RuntimeError("traversal loader exhausted before planned batches")
                    break
                t1 = time.perf_counter()
                timing_stats["sampling"] += t1 - t0
                batch_size_local = int(getattr(batch_cpu, "batch_size", 0))
                if batch_size_local == 0:
                    if self.sampling_protocol == TRAVERSAL:
                        raise RuntimeError("traversal loader emitted an empty batch")
                    continue
                t_transfer_start = time.perf_counter()
                n_id_gpu = native_call("DATA", "index_transfer", batch_cpu.n_id.to, self.device)
                edge_index_gpu = native_call("DATA", "edge_transfer", batch_cpu.edge_index.to, self.device)
                batch_x_gpu = native_call("DATA", "feature_gather", lambda: self.data_partition.x[n_id_gpu])
                batch_y_gpu = native_call(
                    "DATA", "label_gather", lambda: self.data_partition.y[n_id_gpu[:batch_size_local]]
                )
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                t_transfer_end = time.perf_counter()
                timing_stats["data_transfer"] += t_transfer_end - t_transfer_start
                t_forward_start = time.perf_counter()
                optimizer.zero_grad()
                out = native_call("COMPUTE", "forward", model, batch_x_gpu, edge_index_gpu)
                loss = native_call("COMPUTE", "loss", F.cross_entropy, out[:batch_size_local], batch_y_gpu)
                t_forward_end = time.perf_counter()
                timing_stats["forward"] += t_forward_end - t_forward_start
                if not bool(torch.isfinite(loss.detach()).all()):
                    raise CandidateNumericalFailure(
                        f"worker {self.worker_id} {self.state_transport_mode} 非有限 loss（{loss.item()}），于 optimizer.step 前终止本步同步",
                        detail={
                            "kind": NON_FINITE_LOSS,
                            "worker_id": int(self.worker_id),
                            "location": "ca_worker_train_on_partition:before_backward",
                            "completed_batches": int(total_steps),
                            "seed_exposures": int(timing_stats["exposure_seed_nodes"]),
                        },
                    )
                t_backward_start = time.perf_counter()
                native_call("COMPUTE", "backward", loss.backward)
                t_backward_end = time.perf_counter()
                timing_stats["backward"] += t_backward_end - t_backward_start
                t_optimizer_start = time.perf_counter()
                native_call("UPDATE", "optimizer_step", optimizer.step)
                t_optimizer_end = time.perf_counter()
                timing_stats["optimizer_step"] += t_optimizer_end - t_optimizer_start
                total_loss += loss.item()
                total_steps += 1
                step_count += 1
                timing_stats["exposure_seed_nodes"] += float(batch_size_local)
                timing_stats["exposure_steps"] += 1.0
                if self.sampling_protocol == TRAVERSAL:
                    self._sampling_batches += 1
                    self._sampling_seeds += batch_size_local
                else:
                    del train_loader, train_iter
                del batch_cpu, n_id_gpu, edge_index_gpu
                del batch_x_gpu, batch_y_gpu, out, loss
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            profile_boundary()
        total_time = sum((v for k, v in timing_stats.items() if not k.startswith("exposure_")))
        if total_time > 0:
            compute_time = timing_stats["forward"] + timing_stats["backward"]
            self.logger.logger.info(
                f"[性能分析-CA] Worker {self.worker_id} - 总时间={total_time:.2f}s, 模型构建={timing_stats['model_build']:.4f}s ({timing_stats['model_build'] / total_time * 100:.1f}%), 模型迁移={timing_stats['model_migration']:.4f}s ({timing_stats['model_migration'] / total_time * 100:.1f}%), 采样={timing_stats['sampling']:.2f}s ({timing_stats['sampling'] / total_time * 100:.1f}%), 数据传输={timing_stats['data_transfer']:.2f}s ({timing_stats['data_transfer'] / total_time * 100:.1f}%), 计算时间={compute_time:.2f}s ({compute_time / total_time * 100:.1f}%), [前向={timing_stats['forward']:.2f}s, 反向={timing_stats['backward']:.2f}s], 参数更新={timing_stats['optimizer_step']:.2f}s ({timing_stats['optimizer_step'] / total_time * 100:.1f}%)"
            )
        avg_loss = total_loss / total_steps if total_steps > 0 else 0.0
        self.logger.logger.debug(f"Worker {self.worker_id} 训练完成，平均损失: {avg_loss:.4f}")
        if self.state_transport_mode == STATE_TRANSPORT_CPU_V1:
            t_state_export_start = time.perf_counter()
            outbound_state = native_call("COMM/SYNC", "state_export", state_to_cpu_copy, model.state_dict())
            timing_stats["state_export"] += time.perf_counter() - t_state_export_start
            if self.numerical_failure_protocol is not None:
                self._raise_if_nonfinite_outbound(outbound_state, total_steps, timing_stats)
            assert_finite_state(outbound_state, context=f"worker {self.worker_id} 出站 state（cpu_v1）")
            return (outbound_state, avg_loss, timing_stats)
        outbound_state = model.state_dict()
        if self.numerical_failure_protocol is not None:
            self._raise_if_nonfinite_outbound(outbound_state, total_steps, timing_stats)
        return (outbound_state, avg_loss, timing_stats)

    def _raise_if_nonfinite_outbound(self, state: Dict, total_steps: int, timing_stats: Dict[str, float]) -> None:
        bad = nonfinite_state_keys(state)
        if bad:
            raise CandidateNumericalFailure(
                f"worker {self.worker_id} 出站 state 含 NaN/Inf: {bad[:4]}",
                detail={
                    "kind": NON_FINITE_STATE,
                    "worker_id": int(self.worker_id),
                    "location": "ca_worker_train_on_partition:outbound_state",
                    "completed_batches": int(total_steps),
                    "seed_exposures": int(timing_stats["exposure_seed_nodes"]),
                },
            )

    @native_scope("native_score")
    def evaluate_on_partition(self, arch_spec: Dict[str, Any], model_state: Dict) -> Dict[str, Any]:
        try:
            return self._evaluate_on_partition_impl(arch_spec, model_state)
        finally:
            close_neighbor_loader(self._eval_loader)
            self._eval_loader = None

    def _evaluate_on_partition_impl(self, arch_spec: dict[str, Any], model_state: dict) -> dict[str, Any]:
        input_dim = self.data_partition.num_node_features
        output_dim = self.config.get("num_classes", 7)
        if self.state_transport_mode == STATE_TRANSPORT_CPU_V1 and model_state is not None:
            assert_cpu_state(model_state, context=f"worker {self.worker_id} 入站 state（evaluate_on_partition）")
        model = ModelBuilder.build_model(arch_spec, input_dim, output_dim, self.config).to(self.device)
        model.load_state_dict(model_state)
        model.eval()
        with torch.no_grad():
            assert hasattr(self.data_partition_cpu, "eval_mask"), f"Worker {self.worker_id} 分区必须包含eval_mask"
            eval_mask = self.data_partition_cpu.eval_mask
            assert isinstance(eval_mask, torch.Tensor), f"Worker {self.worker_id} eval_mask必须是torch.Tensor"
            if eval_mask.sum() == 0:
                self.logger.logger.debug(f"Worker {self.worker_id} 未分配评估节点")
                return {
                    "worker_id": self.worker_id,
                    "total_eval_nodes": 0,
                    "correct_eval_nodes": 0,
                    "correct_node_ids": [],
                    "incorrect_node_ids": [],
                }
            assert self.global_node_ids is not None, f"Worker {self.worker_id} 必须有global_node_ids映射"
            neighbor_sizes = self._resolve_neighbor_sizes(arch_spec)
            eval_batch_size = self.config.get("eval_batch_size", 1024)
            eval_loader = self._make_neighbor_loader(
                self.sampling_data_cpu,
                num_neighbors=neighbor_sizes,
                input_nodes=eval_mask,
                batch_size=max(1, int(eval_batch_size)),
                shuffle=False,
            )
            self._eval_loader = eval_loader
            total_eval_nodes = 0
            correct_eval_nodes = 0
            correct_ids: List[int] = []
            incorrect_ids: List[int] = []
            for batch in eval_loader:
                batch_size_local = int(getattr(batch, "batch_size", 0))
                if batch_size_local == 0:
                    continue
                seed_local_ids = batch.n_id[:batch_size_local]
                n_id_gpu = batch.n_id.to(self.device)
                edge_index_gpu = batch.edge_index.to(self.device)
                batch_x_gpu = self.data_partition.x[n_id_gpu]
                batch_y_gpu = self.data_partition.y[n_id_gpu[:batch_size_local]]
                out = model(batch_x_gpu, edge_index_gpu)
                if not bool(torch.isfinite(out[:batch_size_local]).all()):
                    raise CandidateNumericalFailure(
                        f"worker {self.worker_id} 评估 logits 含 NaN/Inf",
                        detail={
                            "kind": NON_FINITE_LOGITS,
                            "worker_id": int(self.worker_id),
                            "location": "ca_worker_evaluate_on_partition:before_argmax",
                            "completed_batches": 0,
                            "seed_exposures": 0,
                        },
                    )
                predictions = out[:batch_size_local].argmax(dim=1)
                ground_truth = batch_y_gpu
                correct_mask = predictions == ground_truth
                total_eval_nodes += batch_size_local
                correct_eval_nodes += int(correct_mask.sum().item())
                global_ids = self.global_node_ids[seed_local_ids.to(self.global_node_ids.device)].cpu()
                for gid, is_correct in zip(global_ids.tolist(), correct_mask.cpu().tolist()):
                    if is_correct:
                        correct_ids.append(gid)
                    else:
                        incorrect_ids.append(gid)
                del (
                    seed_local_ids,
                    n_id_gpu,
                    edge_index_gpu,
                    batch_x_gpu,
                    batch_y_gpu,
                    out,
                    predictions,
                    ground_truth,
                    correct_mask,
                    global_ids,
                )
            del eval_loader
            evaluation_result = {
                "worker_id": self.worker_id,
                "total_eval_nodes": int(total_eval_nodes),
                "correct_eval_nodes": int(correct_eval_nodes),
                "correct_node_ids": correct_ids,
                "incorrect_node_ids": incorrect_ids,
            }
            self.logger.logger.debug(
                f"Worker {self.worker_id} 评估完成: {evaluation_result['total_eval_nodes']}个节点, 正确 {evaluation_result['correct_eval_nodes']}"
            )
            return evaluation_result

    def get_val_nodes(self) -> Dict[str, Any]:
        val_nodes = self.data_partition.val_mask.sum().item()
        if val_nodes == 0:
            val_nodes = self.data_partition.test_mask.sum().item()
            mask_type = "test"
        else:
            mask_type = "val"
        val_mask = self.data_partition.val_mask if mask_type == "val" else self.data_partition.test_mask
        val_indices = torch.where(val_mask)[0]
        if self.global_node_ids is not None:
            global_ids = self.global_node_ids[val_indices].cpu().tolist()
        else:
            global_ids = val_indices.cpu().tolist()
        return {
            "worker_id": self.worker_id,
            "num_val_nodes": val_nodes,
            "mask_type": mask_type,
            "global_node_ids": global_ids,
        }

    def warmup_worker(self, warmup_epochs: int = 3) -> Dict[str, Any]:
        warmup_result = {
            "worker_id": self.worker_id,
            "device": str(self.device),
            "gpu_warmed": False,
            "data_warmed": False,
            "model_warmed": False,
            "warmup_time": 0.0,
        }
        import time

        start_time = time.time()
        if self.device.type == "cuda":
            dummy_tensor = torch.randn(1000, 1000, device=self.device)
            for _ in range(5):
                result = torch.matmul(dummy_tensor, dummy_tensor.T)
                result.sum().backward() if result.requires_grad else None
            torch.cuda.synchronize(self.device)
            warmup_result["gpu_warmed"] = True
            self.logger.logger.debug(f"Worker {self.worker_id} GPU预热完成")
        _ = self.data_partition.x.to(self.device)
        _ = self.data_partition.edge_index.to(self.device)
        _ = self.data_partition.y.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        warmup_result["data_warmed"] = True
        self.logger.logger.debug(f"Worker {self.worker_id} 数据预热完成")
        warmup_arch = {
            "layers": [
                {"type": "gcn", "hidden_dim": 32, "act": "relu"},
                {"type": "gcn", "hidden_dim": 16, "act": "relu"},
            ]
        }
        input_dim = self.data_partition.num_node_features
        output_dim = self.config.get("num_classes", 7)
        warmup_model = ModelBuilder.build_model(warmup_arch, input_dim, output_dim, self.config).to(self.device)
        warmup_optimizer = torch.optim.Adam(warmup_model.parameters(), lr=0.01)
        warmup_model.train()
        for _ in range(warmup_epochs):
            warmup_optimizer.zero_grad()
            out = warmup_model(self.data_partition.x, self.data_partition.edge_index)
            train_mask = self.data_partition.train_mask
            if train_mask.sum() > 0:
                loss = F.cross_entropy(out[train_mask], self.data_partition.y[train_mask])
                loss.backward()
                warmup_optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        warmup_result["model_warmed"] = True
        self.logger.logger.debug(f"Worker {self.worker_id} 模型预热完成")
        warmup_result["warmup_time"] = time.time() - start_time
        self.logger.logger.info(f"Worker {self.worker_id} 预热完成，耗时 {warmup_result['warmup_time']:.3f}s")
        return warmup_result


class CABackends:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = GraphNASLogger(name="ca_backends")
        self.num_workers = config.get("num_workers", 2)
        self.dataset_name = config.get("dataset", "Cora")
        self.device_type = config.get("device", "cuda")
        self.ray_address = config.get("ray_address", None)
        self.worker_gpu_ids: List[int] = self._normalize_worker_gpu_ids()
        if self.worker_gpu_ids:
            if len(self.worker_gpu_ids) != self.num_workers:
                self.logger.logger.warning(
                    f"配置的GPU列表长度({len(self.worker_gpu_ids)})与worker数量({self.num_workers})不一致，将按num_workers调整GPU列表（命令行--workers参数优先）"
                )
                if len(self.worker_gpu_ids) > self.num_workers:
                    self.worker_gpu_ids = self.worker_gpu_ids[: self.num_workers]
                    self.logger.logger.info(f"GPU列表已截取为前{self.num_workers}个: {self.worker_gpu_ids}")
                else:
                    original_list = self.worker_gpu_ids.copy()
                    while len(self.worker_gpu_ids) < self.num_workers:
                        idx = len(self.worker_gpu_ids)
                        self.worker_gpu_ids.append(original_list[idx % len(original_list)])
                    self.logger.logger.info(f"GPU列表已循环扩展为{self.num_workers}个: {self.worker_gpu_ids}")
        self._apply_sampling_config()
        self.state_transport_mode = parse_state_transport_mode(config)
        self.sampling_protocol = parse_sampling_protocol(config)
        if self.sampling_protocol == TRAVERSAL:
            training = config.get("training", {})
            validate_traversal_training(
                training.get("epochs_per_round", 1), training.get("batch_size"), training.get("steps_per_epoch")
            )
        self.numerical_failure_protocol = parse_numerical_failure_protocol(config.get("numerical_failure_protocol"))
        if self.state_transport_mode == STATE_TRANSPORT_CPU_V1:
            self._assert_driver_cuda_free("CABackends 初始化（cpu_v1）")
        self.logger.logger.info(
            f"state_transport_mode={self.state_transport_mode}"
            + (
                "（driver 仅 CPU 聚合，不创建 CUDA 上下文）"
                if self.state_transport_mode == STATE_TRANSPORT_CPU_V1
                else "（历史行为：出站保持当前设备，driver 按第一份 state 设备聚合）"
            )
        )
        self.assigned_gpu_ids: List[int] = []
        self.ray_initialized = False
        self.cluster_resources = {}
        self.devices = self._setup_devices()
        self.partitions = []
        self._partition_train_counts = None
        self._partition_info = None
        self.workers = []
        self._initialize_ray_cluster()
        self.logger.logger.info(f"CABackends 初始化完成，使用 {self.num_workers} 个worker，数据集: {self.dataset_name}")

    def _assert_driver_cuda_free(self, context: str) -> None:
        if torch.cuda.is_initialized():
            raise RuntimeError(
                f"{context}: cpu_v1 driver 进程已初始化 CUDA（torch.cuda.is_initialized()=True）；独占 GPU 合同要求 driver 始终 CPU-only，停止本任务不改任何全局状态"
            )

    def _initialize_ray_cluster(self) -> None:
        if not ray.is_initialized():
            if self.ray_address:
                ray.init(address=self.ray_address)
                self.logger.logger.info(f"连接到Ray集群: {self.ray_address}")
            else:
                ray_config = {}
                if self.device_type == "cuda" and torch.cuda.is_available():
                    ray_config["num_gpus"] = torch.cuda.device_count()
                ray.init(**ray_config)
                self.logger.logger.info("初始化本地Ray集群")
        self.ray_initialized = True
        self.cluster_resources = ray.cluster_resources()
        self.logger.logger.info(f"Ray集群资源: {self.cluster_resources}")

    def _normalize_worker_gpu_ids(self) -> List[int]:
        workers_cfg = self.config.get("workers")
        if not isinstance(workers_cfg, (list, tuple)):
            return []
        normalized: List[int] = []
        for idx, gpu_id in enumerate(workers_cfg):
            try:
                normalized.append(int(gpu_id))
            except (TypeError, ValueError):
                self.logger.logger.warning(f"忽略无效的GPU编号配置 workers[{idx}]={gpu_id}")
        return normalized

    def _apply_sampling_config(self) -> None:
        training = self.config.get("training", {})
        if self.config.get("neighbor_sizes") is None and self.config.get("fan_out") is None:
            sizes = training.get("neighbor_sizes")
            if sizes is None:
                sizes = training.get("fan_out")
            if sizes is not None:
                self.config["neighbor_sizes"] = sizes
        if "neighbor_sizes" not in self.config:
            fan_out = self.config.get("fan_out")
            if fan_out is not None:
                self.config["neighbor_sizes"] = fan_out
        neighbor_sizes = self.config.get("neighbor_sizes")
        if isinstance(neighbor_sizes, (list, tuple)) and neighbor_sizes:
            default_size = neighbor_sizes[-1]
            self.config.setdefault("default_neighbor_size", default_size)

    def _setup_devices(self) -> List[torch.device]:
        self.assigned_gpu_ids = []
        if self.device_type == "cuda":
            if torch.cuda.is_available():
                visible_gpu_total = torch.cuda.device_count()
                if visible_gpu_total < self.num_workers:
                    self.logger.logger.warning(
                        f"可见GPU数量({visible_gpu_total}) 少于 worker 数({self.num_workers})，Ray可能无法分配全部worker"
                    )
                devices = [torch.device("cuda:0") for _ in range(self.num_workers)]
                if self.worker_gpu_ids:
                    self.assigned_gpu_ids = self.worker_gpu_ids[: self.num_workers]
                    self.logger.logger.info(f"使用配置的GPU列表: {self.worker_gpu_ids}")
                else:
                    self.assigned_gpu_ids = list(range(self.num_workers))
                    self.logger.logger.info("未指定GPU列表，按Ray分配顺序使用可见GPU")
                self.logger.logger.info(f"可见GPU数量: {visible_gpu_total}")
                self.logger.logger.info(f"设备配置: {devices}")
                return devices
            self.logger.logger.warning("未检测到可用GPU，自动切换到CPU设备")
            return self._setup_cpu_devices()
        return self._setup_cpu_devices()

    def _setup_cpu_devices(self) -> List[torch.device]:
        devices = [torch.device("cpu") for _ in range(self.num_workers)]
        self.assigned_gpu_ids = []
        self.logger.logger.info("使用CPU设备")
        self.logger.logger.info(f"设备配置: {devices}")
        return devices

    @native_scope("setup", driver=True)
    def setup_distributed_training(self, num_workers: Optional[int] = None) -> None:
        if num_workers is not None:
            self.num_workers = num_workers
            self.devices = self._setup_devices()
        self._partition_train_counts = None
        self._partition_info = None
        self.logger.logger.info("开始生成数据分区...")
        partition_strategy = self.config.get("partition_strategy", "balanced_stratified_khop")
        with _shield_driver_cuda_rng(self.state_transport_mode):
            self.partitions = PartitionGraph.get_partitions(
                dataset_name=self.dataset_name, num_partitions=self.num_workers, max_hops=2, strategy=partition_strategy
            )
        if self.sampling_protocol == TRAVERSAL:
            self.traversal_partition_counts()
        for i, partition in enumerate(self.partitions):
            train_nodes = partition.train_mask.sum().item()
            val_nodes = partition.val_mask.sum().item()
            test_nodes = partition.test_mask.sum().item()
            self.logger.logger.info(
                f"分区 {i}: {partition.num_nodes} 节点, 训练={train_nodes}, 验证={val_nodes}, 测试={test_nodes}"
            )
        self.workers = []
        for i in range(self.num_workers):
            if self.device_type == "cuda" and torch.cuda.is_available():
                worker = RayWorker.options(num_gpus=1).remote(
                    worker_id=i, data_partition=self.partitions[i], device=self.devices[i], config=self.config
                )
            else:
                worker = RayWorker.options(num_gpus=0, num_cpus=2).remote(
                    worker_id=i, data_partition=self.partitions[i], device=self.devices[i], config=self.config
                )
            self.workers.append(worker)
            if self.device_type == "cuda" and torch.cuda.is_available():
                physical_gpu = None
                if self.assigned_gpu_ids and i < len(self.assigned_gpu_ids):
                    physical_gpu = self.assigned_gpu_ids[i]
                if physical_gpu is not None:
                    bind_desc = f"cuda:0 (physical gpu {physical_gpu})"
                else:
                    bind_desc = str(self.devices[i])
            else:
                bind_desc = str(self.devices[i])
            self.logger.logger.info(f"Worker {i} 绑定到 {bind_desc}")
        self._partition_train_counts = (
            self.traversal_partition_counts() if self.sampling_protocol == TRAVERSAL else None
        )
        self._partition_info = self.get_partition_info()
        self.partitions = []
        self.logger.logger.info("分布式训练环境设置完成")

    def warmup_system(self, warmup_epochs: int = 3, warmup_architectures: int = 2) -> Dict[str, Any]:
        if not self.workers:
            raise RuntimeError("请先调用 setup_distributed_training() 初始化环境")
        import time

        total_start_time = time.time()
        warmup_result = {
            "total_workers": len(self.workers),
            "worker_warmup_time": 0.0,
            "architecture_warmup_time": 0.0,
            "total_warmup_time": 0.0,
            "workers_warmed": 0,
            "architectures_tested": 0,
            "warmup_successful": False,
        }
        self.logger.logger.info(f"开始系统预热：{len(self.workers)}个worker，{warmup_architectures}个测试架构")
        worker_warmup_start = time.time()
        self.logger.logger.info("阶段1：Worker预热...")
        worker_warmup_futures = []
        for worker in self.workers:
            future = worker.warmup_worker.remote(warmup_epochs)
            worker_warmup_futures.append(future)
        worker_warmup_results = ray.get(worker_warmup_futures)
        successful_workers = 0
        for result in worker_warmup_results:
            if result.get("gpu_warmed", False) and result.get("model_warmed", False):
                successful_workers += 1
                self.logger.logger.debug(f"Worker {result['worker_id']} 预热成功，耗时 {result['warmup_time']:.3f}s")
            else:
                self.logger.logger.warning(f"Worker {result['worker_id']} 预热失败")
        warmup_result["workers_warmed"] = successful_workers
        warmup_result["worker_warmup_time"] = time.time() - worker_warmup_start
        self.logger.logger.info(
            f"Worker预热完成：{successful_workers}/{len(self.workers)} 成功，耗时 {warmup_result['worker_warmup_time']:.3f}s"
        )
        arch_warmup_start = time.time()
        self.logger.logger.info("阶段2：架构预热...")
        test_architectures = [
            {
                "layers": [
                    {"type": "gcn", "hidden_dim": 64, "act": "relu"},
                    {"type": "gcn", "hidden_dim": 32, "act": "relu"},
                ]
            },
            {
                "layers": [
                    {"type": "gat", "hidden_dim": 32, "heads": 2, "act": "elu"},
                    {"type": "gcn", "hidden_dim": 16, "act": "relu"},
                ]
            },
        ]
        architectures_tested = 0
        for i, arch_spec in enumerate(test_architectures[:warmup_architectures]):
            try:
                self.logger.logger.debug(f"测试架构 {i + 1}/{warmup_architectures}")
                _, warmup_loss, _ = self.train_epoch(arch_spec, epochs=1)
                architectures_tested += 1
                self.logger.logger.debug(f"架构 {i + 1} 预热成功，损失: {warmup_loss:.4f}")
            except Exception as e:
                self.logger.logger.warning(f"架构 {i + 1} 预热失败: {e}")
        warmup_result["architectures_tested"] = architectures_tested
        warmup_result["architecture_warmup_time"] = time.time() - arch_warmup_start
        self.logger.logger.info(
            f"架构预热完成：{architectures_tested}/{warmup_architectures} 成功，耗时 {warmup_result['architecture_warmup_time']:.3f}s"
        )
        warmup_result["total_warmup_time"] = time.time() - total_start_time
        warmup_result["warmup_successful"] = successful_workers >= len(self.workers) * 0.8 and architectures_tested > 0
        if warmup_result["warmup_successful"]:
            self.logger.logger.info(
                f"系统预热成功完成！总耗时: {warmup_result['total_warmup_time']:.3f}s, Worker成功率: {successful_workers}/{len(self.workers)}, 架构测试: {architectures_tested}/{warmup_architectures}"
            )
        else:
            self.logger.logger.warning(
                f"系统预热部分失败！总耗时: {warmup_result['total_warmup_time']:.3f}s, Worker成功率: {successful_workers}/{len(self.workers)}, 架构测试: {architectures_tested}/{warmup_architectures}"
            )
        return warmup_result

    def update_training_config(self, config_updates: Dict[str, Any]) -> None:
        if not isinstance(config_updates, dict) or not config_updates:
            return
        if "state_transport_mode" in config_updates:
            new_mode = config_updates["state_transport_mode"]
            if new_mode != self.state_transport_mode:
                raise RuntimeError(
                    f"运行中不允许切换 state_transport_mode （当前 {self.state_transport_mode}，请求 {new_mode!r}）"
                )
        if (
            "numerical_failure_protocol" in config_updates
            and config_updates["numerical_failure_protocol"] != self.numerical_failure_protocol
        ):
            raise RuntimeError("运行中不允许切换 numerical_failure_protocol")
        if config_updates.get("sampling_protocol", self.sampling_protocol) != self.sampling_protocol:
            raise RuntimeError("运行中不允许切换 sampling_protocol")
        self.config.update(config_updates)
        if not self.workers:
            return
        update_futures = [worker.update_training_config.remote(config_updates) for worker in self.workers]
        ray.get(update_futures)

    def traversal_partition_counts(self):
        if self._partition_train_counts is not None:
            return list(self._partition_train_counts)
        partitions = self.partitions
        if partitions is None or len(partitions) != self.num_workers:
            raise RuntimeError("traversal partition count does not match workers")
        ids = []
        for partition in partitions:
            global_ids = getattr(partition, "global_node_ids", None)
            if global_ids is None:
                raise RuntimeError("traversal requires global_node_ids to verify seed ownership")
            seeds = global_ids.cpu()[partition.train_mask.cpu()]
            if seeds.numel() == 0:
                raise RuntimeError("traversal rejects empty training partitions")
            ids.append(seeds)
        all_ids = torch.cat(ids)
        if torch.unique(all_ids).numel() != all_ids.numel():
            raise RuntimeError("traversal training seed ownership is not unique")
        return [int(x.numel()) for x in ids]

    @native_scope("train_epoch", driver=True)
    def train_epoch(
        self,
        arch_spec,
        model_state=None,
        epochs=1,
        batch_size=None,
        steps_per_epoch=None,
        candidate_id=None,
        epoch_offset=0,
    ):
        if self.sampling_protocol != TRAVERSAL:
            return self._train_epoch_impl(arch_spec, model_state, epochs, batch_size, steps_per_epoch)
        import uuid

        validate_traversal_training(epochs, batch_size, steps_per_epoch)
        if type(epoch_offset) is not int or epoch_offset < 0:
            raise ValueError("epoch_offset must be a nonnegative integer")
        workload = traversal_workload(self.traversal_partition_counts(), epochs, batch_size)
        context = (candidate_id or uuid.uuid4().hex, epoch_offset)
        try:
            result = self._train_epoch_impl(
                arch_spec, model_state, epochs, batch_size, workload["sync_steps"] // epochs, context
            )
            for field, planned in {
                "exposure_steps": "local_updates",
                "exposure_seed_nodes": "seed_exposures",
                "exposure_sync_steps": "sync_steps",
                "exposure_epochs": "epochs",
                "exposure_worker_epochs": "worker_epochs",
                "exposure_tail_noops": "tail_noops",
            }.items():
                if result[2].get(field) != workload[planned]:
                    raise RuntimeError(f"traversal workload mismatch: {field}")
            return result
        finally:
            outcomes = _collect_worker_outcomes([w.reset_sampling_state.remote() for w in self.workers])
            for ok, value in outcomes:
                if not ok:
                    raise RuntimeError("failed to reset CA sampling state") from value

    def _train_epoch_impl(
        self,
        arch_spec: Dict[str, Any],
        model_state: Optional[Dict] = None,
        epochs: int = 1,
        batch_size: Optional[int] = None,
        steps_per_epoch: Optional[int] = None,
        sampling_context=None,
    ) -> Tuple[Dict, float, Dict[str, float]]:
        if not self.workers:
            raise RuntimeError("请先调用 setup_distributed_training() 初始化环境")
        syncs_per_epoch = steps_per_epoch if steps_per_epoch and steps_per_epoch > 0 else 1
        total_steps = epochs * syncs_per_epoch
        self.logger.logger.info(
            f"开始batch级同步训练，{len(self.workers)} 个worker，总steps={total_steps}, batch_size={batch_size}"
        )
        current_state = model_state
        accumulated_loss = 0.0
        completed_steps = 0
        import time

        train_epoch_start = time.perf_counter()
        total_sync_time = 0.0
        total_transfer_time = 0.0
        total_compute_time = 0.0
        aggregated_timing = {
            "model_build": 0.0,
            "model_migration": 0.0,
            "sampling": 0.0,
            "data_transfer": 0.0,
            "forward": 0.0,
            "backward": 0.0,
            "optimizer_step": 0.0,
            "state_export": 0.0,
            "exposure_seed_nodes": 0.0,
            "exposure_steps": 0.0,
        }
        if sampling_context is not None:
            aggregated_timing.update({key: 0.0 for key in COUNTERS})
        for step in range(total_steps):
            training_futures = []
            for worker in self.workers:
                future = worker.train_on_partition.remote(
                    arch_spec,
                    current_state,
                    epochs=1,
                    batch_size=batch_size,
                    steps_per_epoch=1,
                    **{"sampling_context": (sampling_context[0], sampling_context[1] + step // syncs_per_epoch)}
                    if sampling_context is not None
                    else {},
                )
                training_futures.append(future)
            ray_get_start = time.perf_counter()
            if self.numerical_failure_protocol is None:
                training_results = native_call(None, "train_rpc_wait", ray.get, training_futures, cuda=False)
            else:
                outcomes = _collect_worker_outcomes(training_futures)
                numeric = classify_worker_failures(outcomes)
                if numeric is not None:
                    self._raise_candidate_failure(
                        numeric,
                        outcomes,
                        aggregated_timing,
                        completed_steps,
                        step,
                        time.perf_counter() - train_epoch_start,
                    )
                training_results = [value for _, value in outcomes]
            ray_get_end = time.perf_counter()
            step_ray_get_time = ray_get_end - ray_get_start
            worker_states = []
            batch_loss = 0.0
            worker_total_times = []
            for worker_state, worker_loss, worker_timing in training_results:
                worker_states.append(worker_state)
                batch_loss += worker_loss
                for key in aggregated_timing:
                    aggregated_timing[key] += worker_timing.get(key, 0.0)
                worker_total_times.append(sum((v for k, v in worker_timing.items() if not k.startswith("exposure_"))))
            if self.state_transport_mode == STATE_TRANSPORT_CPU_V1:
                self._assert_driver_cuda_free(f"cpu_v1 第 {step + 1} 个同步步 ray.get 后")
                validate_states_for_cpu_sync(worker_states)
            max_worker_time = max(worker_total_times) if worker_total_times else 0.0
            step_ray_comm = max(0.0, step_ray_get_time - max_worker_time)
            total_transfer_time += step_ray_comm
            sync_start = time.perf_counter()
            current_state = native_call(
                "COMM/SYNC", "parameter_aggregate", self.synchronize_parameters, worker_states, cuda=False
            )
            sync_end = time.perf_counter()
            if self.numerical_failure_protocol is not None:
                bad = nonfinite_state_keys(current_state)
                if bad:
                    raise CandidateNumericalFailure(
                        f"CA driver 聚合态含 NaN/Inf: {bad[:4]}",
                        detail={
                            "kind": NON_FINITE_STATE,
                            "worker_ids": list(range(len(self.workers))),
                            "location": f"ca_driver_aggregate:sync_step{step + 1}",
                            "completed_batches": int(aggregated_timing["exposure_steps"]),
                            "seed_exposures": int(aggregated_timing["exposure_seed_nodes"]),
                            "completed_sync_steps": int(completed_steps),
                            "partial_timing": dict(aggregated_timing),
                            "elapsed_seconds": float(time.perf_counter() - train_epoch_start),
                        },
                    )
            step_aggregate_time = sync_end - sync_start
            total_compute_time += step_aggregate_time
            step_sync_time = step_ray_comm + step_aggregate_time
            total_sync_time += step_sync_time
            accumulated_loss += batch_loss / len(self.workers)
            completed_steps += 1
            if sampling_context is not None:
                aggregated_timing["exposure_sync_steps"] += 1.0
                if completed_steps % syncs_per_epoch == 0:
                    aggregated_timing["exposure_epochs"] += 1.0
            if (step + 1) % 10 == 0 or step + 1 == total_steps:
                self.logger.logger.info(
                    f"Step {step + 1}/{total_steps} 完成，当前batch平均loss: {batch_loss / len(self.workers):.4f}, 同步时间: {step_sync_time:.4f}s (Ray通信={step_ray_comm:.4f}s, 参数聚合={step_aggregate_time:.4f}s)"
                )
        avg_loss = accumulated_loss / completed_steps if completed_steps > 0 else 0.0
        self.logger.logger.info(f"Batch级同步训练完成，平均损失: {avg_loss:.4f}")
        timing_summary = {**aggregated_timing, "sync_time": total_sync_time}
        self.logger.logger.debug(
            f"CA同步时间分解: 总计={total_sync_time:.3f}s (Ray通信={total_transfer_time:.3f}s, 参数聚合={total_compute_time:.3f}s)"
        )
        return (current_state, avg_loss, timing_summary)

    def _raise_candidate_failure(
        self,
        numeric: List[Dict[str, Any]],
        outcomes: List[Tuple[bool, Any]],
        aggregated_timing: Dict[str, float],
        completed_steps: int,
        step: int,
        elapsed: float,
    ) -> None:
        timing = dict(aggregated_timing)
        for ok, value in outcomes:
            if ok:
                _, _, worker_timing = value
                for key in timing:
                    timing[key] += float(worker_timing.get(key, 0.0))
        completed_batches = int(timing["exposure_steps"])
        seed_exposures = int(timing["exposure_seed_nodes"])
        for detail in numeric:
            completed_batches += int(detail.get("completed_batches", 0))
            seed_exposures += int(detail.get("seed_exposures", 0))
        first = numeric[0]
        raise CandidateNumericalFailure(
            f"CA 候选数值失败（同步步 {step + 1}）：{first.get('kind')} @ worker {first.get('worker_id')}",
            detail={
                "kind": first.get("kind"),
                "worker_ids": sorted({int(d["worker_id"]) for d in numeric}),
                "location": f"{first.get('location')}:sync_step{step + 1}",
                "completed_batches": completed_batches,
                "seed_exposures": seed_exposures,
                "completed_sync_steps": int(completed_steps),
                "partial_timing": {
                    **timing,
                    "exposure_steps": float(completed_batches),
                    "exposure_seed_nodes": float(seed_exposures),
                },
                "elapsed_seconds": float(elapsed),
                "worker_failures": [dict(d) for d in numeric],
            },
        )

    @native_scope("native_score", driver=True)
    def evaluate_model(self, arch_spec: Dict[str, Any], model_state: Dict) -> Dict[str, Any]:
        if not self.workers:
            raise RuntimeError("请先调用 setup_distributed_training() 初始化环境")
        self.logger.logger.info("开始分布式模型评估...")
        evaluation_futures = [worker.evaluate_on_partition.remote(arch_spec, model_state) for worker in self.workers]
        if self.numerical_failure_protocol is None:
            evaluation_results = ray.get(evaluation_futures)
        else:
            outcomes = _collect_worker_outcomes(evaluation_futures)
            numeric = classify_worker_failures(outcomes)
            if numeric is not None:
                first = numeric[0]
                raise CandidateNumericalFailure(
                    f"CA 候选评估 logits 非有限 @ worker {first.get('worker_id')}",
                    detail={
                        "kind": NON_FINITE_LOGITS,
                        "worker_ids": sorted({int(d["worker_id"]) for d in numeric}),
                        "location": str(first.get("location")),
                        "completed_batches": 0,
                        "seed_exposures": 0,
                        "worker_failures": [dict(d) for d in numeric],
                    },
                )
            evaluation_results = [value for _, value in outcomes]
        if self.state_transport_mode == STATE_TRANSPORT_CPU_V1:
            self._assert_driver_cuda_free("cpu_v1 evaluate_model ray.get 后")
        total_correct = sum((result.get("correct_eval_nodes", 0) for result in evaluation_results))
        total_nodes = sum((result.get("total_eval_nodes", 0) for result in evaluation_results))
        if total_nodes == 0:
            self.logger.logger.warning("没有找到任何验证节点")
            return {
                "global_accuracy": 0.0,
                "total_unique_nodes": 0,
                "correct_predictions": 0,
                "worker_stats": [],
                "evaluation_successful": False,
            }
        global_accuracy = total_correct / total_nodes
        worker_stats = []
        for result in evaluation_results:
            worker_id = result.get("worker_id")
            total_eval_nodes = result.get("total_eval_nodes", 0)
            correct_eval_nodes = result.get("correct_eval_nodes", 0)
            worker_accuracy = correct_eval_nodes / total_eval_nodes if total_eval_nodes > 0 else 0.0
            worker_stats.append(
                {
                    "worker_id": worker_id,
                    "assigned_eval_nodes": total_eval_nodes,
                    "correct_eval_nodes": correct_eval_nodes,
                    "accuracy": worker_accuracy,
                }
            )
        evaluation_result = {
            "global_accuracy": global_accuracy,
            "total_unique_nodes": total_nodes,
            "correct_predictions": total_correct,
            "incorrect_predictions": total_nodes - total_correct,
            "worker_stats": worker_stats,
            "evaluation_successful": True,
        }
        self.logger.logger.info(f"分布式评估完成 - 全局准确率: {global_accuracy:.4f}, 总节点: {total_nodes}")
        return evaluation_result

    def analyze_evaluation_result(self, eval_result: Dict[str, Any]) -> str:
        if not eval_result.get("evaluation_successful", False):
            return "评估失败：没有找到有效的验证节点"
        lines = []
        lines.append("=" * 60)
        lines.append("分布式评估结果报告")
        lines.append("=" * 60)
        lines.append(f"全局准确率: {eval_result['global_accuracy']:.4f}")
        lines.append(f"正确预测: {eval_result['correct_predictions']}/{eval_result['total_unique_nodes']}")
        lines.append(f"\n数据统计:")
        lines.append(f"  唯一验证节点: {eval_result['total_unique_nodes']}")
        lines.append(f"  原始验证节点: {eval_result.get('total_raw_nodes', eval_result['total_unique_nodes'])}")
        duplicate_nodes = eval_result.get("duplicate_nodes", 0)
        lines.append(f"  重复节点数: {duplicate_nodes}")
        total_raw_nodes = eval_result.get("total_raw_nodes", eval_result["total_unique_nodes"])
        if duplicate_nodes > 0 and total_raw_nodes > 0:
            overlap_rate = duplicate_nodes / total_raw_nodes * 100
            lines.append(f"  重复率: {overlap_rate:.2f}%")
        lines.append(f"\nWorker统计:")
        for worker_stat in eval_result["worker_stats"]:
            assigned_nodes = worker_stat.get("assigned_eval_nodes", worker_stat.get("num_eval_nodes", 0))
            accuracy = worker_stat.get("accuracy")
            if accuracy is None and assigned_nodes:
                accuracy = worker_stat.get("correct_eval_nodes", 0) / assigned_nodes
            elif accuracy is None:
                accuracy = 0.0
            lines.append(f"  Worker {worker_stat['worker_id']}: 本地准确率={accuracy:.4f}, 节点数={assigned_nodes}")
        class_accuracies = eval_result.get("class_accuracies", {})
        if class_accuracies:
            lines.append(f"\n各类别准确率:")
            class_counts = eval_result.get("class_counts", {})
            for class_id, accuracy in class_accuracies.items():
                count = class_counts.get(class_id, 0)
                lines.append(f"  类别 {class_id}: {accuracy:.4f} ({count}个节点)")
        lines.append("=" * 60)
        return "\n".join(lines)

    def synchronize_parameters(self, model_states: List[Dict]) -> Dict:
        if not model_states:
            raise ValueError("模型参数列表不能为空")
        param_names = model_states[0].keys()
        synchronized_state = {}
        for param_name in param_names:
            param_tensors = [state[param_name] for state in model_states]
            target_device = param_tensors[0].device
            param_tensors = [tensor.to(target_device) for tensor in param_tensors]
            if len(param_tensors) > 1:
                stacked_params = torch.stack(param_tensors, dim=0)
                avg_param = torch.mean(stacked_params, dim=0)
            else:
                avg_param = param_tensors[0]
            synchronized_state[param_name] = avg_param
        self.logger.logger.debug(f"参数同步完成，同步了{len(param_names)}个参数")
        return synchronized_state

    def get_partition_info(self) -> Dict[str, Any]:
        if self._partition_info is not None:
            import copy

            return copy.deepcopy(self._partition_info)
        if not self.partitions:
            return {}
        info = {
            "num_partitions": len(self.partitions),
            "total_nodes": sum((p.num_nodes for p in self.partitions)),
            "total_edges": sum((p.num_edges for p in self.partitions)),
            "partitions": [],
        }
        for i, partition in enumerate(self.partitions):
            partition_info = {
                "id": i,
                "nodes": partition.num_nodes,
                "edges": partition.num_edges,
                "train_nodes": partition.train_mask.sum().item(),
                "val_nodes": partition.val_mask.sum().item(),
                "test_nodes": partition.test_mask.sum().item(),
            }
            info["partitions"].append(partition_info)
        return info

    def shutdown(self) -> None:
        self.logger.logger.info("正在关闭 CABackends...")
        for worker in self.workers:
            try:
                ray.kill(worker)
            except Exception as e:
                self.logger.logger.debug(f"终止 worker 时出错: {e}")
        self.workers = []
        self.partitions = None
        self._partition_train_counts = None
        self._partition_info = None
        if self.state_transport_mode == STATE_TRANSPORT_CPU_V1 and torch.cuda.is_initialized():
            self.logger.logger.error("cpu_v1 shutdown 后检测到 driver 已初始化 CUDA（合同违规，已照录）")
        self.logger.logger.info("CABackends 资源清理完成")
