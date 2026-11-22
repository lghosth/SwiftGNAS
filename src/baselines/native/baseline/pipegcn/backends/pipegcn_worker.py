from __future__ import annotations
import hashlib
import threading
import time
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.sampler import NeighborSampler
from baselines.native.core.neighbor_loader_lifecycle import NeighborSamplerCache, close_neighbor_loader
from baselines.native.baseline.pipegcn.components.v2_common_space import (
    CommonSpaceError,
    model_schema_digest,
    validate_arch_spec,
)
from baselines.native.baseline.pipegcn.components.v2_h1_cache import H1BoundaryCache, H1CacheContractError
from baselines.native.baseline.pipegcn.components.v2_mailbox import (
    DoneReceipt,
    H1Snapshot,
    MailboxClient,
    SnapshotUnchanged,
    build_snapshot_meta,
)
from baselines.native.baseline.pipegcn.components.v2_topology import V2Topology
from baselines.native.core.timing_profile import (
    call as native_call,
    scope as native_scope,
    timed as native_timed,
    batches as native_batches,
)
from baselines.native.core.instance_ledger import (
    NON_FINITE_LOSS,
    NON_FINITE_STATE,
    CandidateNumericalFailure,
    parse_numerical_failure_protocol,
)
from baselines.native.trainer.builder import ModelBuilder
from baselines.native.core.pg_cost_options import StaticInputs, tensor_identity, validate_cost_options

TIMING_KEYS = (
    "loader_init",
    "sampling",
    "data_transfer",
    "forward",
    "backward",
    "optimizer",
    "refresh_compute",
    "refresh_publish",
    "comm_pull",
    "wait",
    "service_refresh",
    "cold_start",
)


class PipeGCNWorkerCancelled(RuntimeError):
    pass


class PipeGCNWaitTimeout(RuntimeError):
    pass


class PipeGCNWorkerCore:
    def __init__(
        self,
        worker_id: int,
        num_workers: int,
        train_seed_global_ids: torch.Tensor,
        full_x: torch.Tensor,
        full_y: torch.Tensor,
        full_edge_index: torch.Tensor,
        partition_assignment: torch.Tensor,
        config: Dict[str, Any],
        *,
        mailbox: Optional[MailboxClient] = None,
        device: str = "cpu",
        clock: Optional[Callable[[], float]] = None,
        sleep_fn: Optional[Callable[[], None]] = None,
        refresh_chunk: int = 4096,
    ):
        self.worker_id = int(worker_id)
        self.num_workers = int(num_workers)
        self.device = torch.device(device)
        self.cost_options = validate_cost_options(config, self.device)
        self.feature_storage = config.get("feature_storage", "cpu_gather_v1")
        self.snapshot_delivery = config.get("snapshot_delivery", "full_v1")
        self.cache_index_reuse = config.get("cache_index_reuse", False)
        self._static_inputs = None
        self.clock = clock or time.time
        self.sleep_fn = sleep_fn or (lambda: time.sleep(0.05))
        self.mailbox = mailbox
        self.full_x = full_x.cpu()
        self.full_y = full_y.cpu()
        self.full_edge_index = full_edge_index.cpu()
        self.partition_assignment = partition_assignment.cpu()
        self.num_global_nodes = int(partition_assignment.numel())
        self.input_dim = int(full_x.size(1))
        self.profile_config = config
        self.num_classes = int(config["num_classes"])
        self.train_seed_ids = torch.as_tensor(train_seed_global_ids, dtype=torch.long).cpu().unique()
        owned = self.partition_assignment == self.worker_id
        self.train_seed_ids = self.train_seed_ids[owned[self.train_seed_ids]]
        self._loader_graph = Data(edge_index=self.full_edge_index, num_nodes=self.num_global_nodes)
        self._sampler_graph_identity = self._loader_graph_identity(self._loader_graph)
        self._train_sampler_cache = NeighborSamplerCache(self._loader_graph, NeighborSampler)
        self._refresh_sampler_cache = NeighborSamplerCache(self._loader_graph, NeighborSampler)
        self._epoch_loader = None
        self._refresh_loader = None
        self._input_mask = torch.zeros(self.num_global_nodes, dtype=torch.bool)
        if self.train_seed_ids.numel() > 0:
            self._input_mask[self.train_seed_ids] = True
        cfg = dict(config)
        self.batch_size = int(cfg["batch_size"])
        fan_out = cfg["fan_out"]
        if not isinstance(fan_out, (list, tuple)) or len(fan_out) != 2 or any((int(v) <= 0 for v in fan_out)):
            raise CommonSpaceError(f"fan_out 必须是两个正整数（两层），得到 {fan_out!r}")
        self.fan_out = [int(fan_out[0]), int(fan_out[1])]
        self.learning_rate = float(cfg["learning_rate"])
        self.weight_decay = float(cfg["weight_decay"])
        self.hidden_dropout = float(cfg["hidden_dropout"])
        self.eval_batch_size = int(cfg["eval_batch_size"])
        self.refresh_interval_steps = int(cfg.get("refresh_interval_steps", 5))
        self.staleness_step_limit = int(cfg.get("staleness_step_limit", 10))
        self.ema_alpha = float(cfg.get("ema_alpha", 0.5))
        self.wait_timeout_seconds = float(cfg.get("wait_timeout_seconds", 120.0))
        if self.batch_size <= 0 or self.eval_batch_size <= 0:
            raise CommonSpaceError("batch_size/eval_batch_size 必须为正")
        if not 0.0 <= self.hidden_dropout < 1.0:
            raise CommonSpaceError(f"hidden_dropout 必须在 [0,1)，得到 {self.hidden_dropout}")
        if self.refresh_interval_steps <= 0 or self.staleness_step_limit <= 0 or self.wait_timeout_seconds <= 0:
            raise CommonSpaceError("refresh_interval/staleness_limit/wait_timeout 必须为正")
        self.refresh_chunk = int(refresh_chunk)
        self.seed_base = int(cfg.get("seed_base", 3200))
        self.numerical_failure_protocol = parse_numerical_failure_protocol(cfg.get("numerical_failure_protocol"))
        self._epoch_batches = 0
        self._epoch_seeds = 0
        self.step_hook = None
        self.topology = V2Topology(self.worker_id, self.num_workers, self.full_edge_index, self.partition_assignment)
        self.instance_id: Optional[str] = None
        self.arch_spec: Optional[Dict[str, Any]] = None
        self.schema_digest: Optional[str] = None
        self.model = None
        self.optimizer = None
        self.epoch_index = 0
        self.step_counter = 0
        self.cache: Optional[H1BoundaryCache] = None
        self._generation = -1
        self._last_refresh_step = -1
        self._steps_on_generation: Dict[int, int] = {}
        self._accepted_messages = 0
        self._rejected_messages = 0
        self.timing: Dict[str, float] = {key: 0.0 for key in TIMING_KEYS}
        self.eval_count = 0
        self._wait_events: List[Dict[str, Any]] = []
        self._consumed_generations: Dict[int, List[Tuple[int, int]]] = {}
        self._step_intervals: List[Tuple[int, float, float]] = []
        self._compute_intervals: List[Tuple[int, float, float]] = []
        self._pending_publishes: List[Tuple[int, "H1Snapshot"]] = []
        self._deferred_publishes_flushed = 0
        self._refresh_generations_published = 0
        self._refresh_node_exposures = 0
        self._refresh_receipts: List[Dict[str, Any]] = []
        if self.feature_storage == "gpu_resident_v1":
            self._setup_inputs()

    @native_scope("setup", config_attr="profile_config")
    def _setup_inputs(self):
        self._static_inputs = StaticInputs(self.full_x, self.full_y, self.device)
        return self._static_inputs.receipt()

    def _index_inputs(self, ids, seed_count=None, *, refresh=False):
        if self.feature_storage == "gpu_resident_v1":
            resident = self._static_inputs
            if resident is None:
                raise RuntimeError("gpu_resident_v1 path missing static input setup")
            resident.check_identity(self.full_x, self.full_y, self.device)
            return native_call(
                None,
                "refresh_feature_prepare" if refresh else "feature_prepare",
                resident.gather,
                ids,
                seed_count,
                cuda=False,
            )
        if "feature_storage" in self.cost_options:
            return native_call(
                None,
                "refresh_feature_prepare" if refresh else "feature_prepare",
                self._cpu_index_inputs,
                ids,
                seed_count,
                cuda=False,
            )
        x = native_call(
            "DATA",
            "refresh_feature_prepare" if refresh else "feature_prepare",
            lambda: self.full_x[ids].to(self.device),
        )
        y = (
            None
            if seed_count is None
            else native_call("DATA", "label_prepare", lambda: self.full_y[ids[:seed_count]].to(self.device))
        )
        return (x, y)

    def _cpu_index_inputs(self, ids, seed_count):
        x_cpu = native_call("DATA", "cpu_feature_gather_allocate", self.full_x.__getitem__, ids, cuda=False)
        x = native_call("DATA", "feature_h2d", x_cpu.to, self.device)
        y = None
        if seed_count is not None:
            y_cpu = native_call(
                "DATA", "cpu_label_gather_allocate", self.full_y.__getitem__, ids[:seed_count], cuda=False
            )
            y = native_call("DATA", "label_h2d", y_cpu.to, self.device)
        return (x, y)

    @staticmethod
    def _loader_graph_identity(data):
        edge = getattr(data, "edge_index", None)
        if not isinstance(edge, torch.Tensor):
            raise RuntimeError("PG sampling graph requires COO edge_index")
        return (id(data), data.num_nodes, tensor_identity(edge))

    def _check_loader_graph(self, data):
        if data is not self._loader_graph or self._loader_graph_identity(data) != self._sampler_graph_identity:
            raise RuntimeError("PG sampling graph changed; create a new worker")

    def _make_train_loader(self, data, **kwargs):
        self._check_loader_graph(data)
        return self._train_sampler_cache.make_loader(NeighborLoader, **kwargs)

    def _make_refresh_loader(self, data, **kwargs):
        self._check_loader_graph(data)
        return self._refresh_sampler_cache.make_loader(NeighborLoader, **kwargs)

    @native_scope("finalize", config_attr="profile_config")
    def release_inputs(self):
        self._train_sampler_cache.clear()
        self._refresh_sampler_cache.clear()
        return (
            native_call("SETUP", "static_input_release", self._static_inputs.release, cuda=False)
            if self._static_inputs is not None
            else None
        )

    def effective_config(self) -> Dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "num_workers": self.num_workers,
            "batch_size": self.batch_size,
            "fan_out": list(self.fan_out),
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "hidden_dropout": self.hidden_dropout,
            "input_dropout": 0.0,
            "attention_dropout": 0.0,
            "eval_batch_size": self.eval_batch_size,
            "refresh_interval_steps": self.refresh_interval_steps,
            "staleness_step_limit": self.staleness_step_limit,
            "ema_alpha": self.ema_alpha,
            "wait_timeout_seconds": self.wait_timeout_seconds,
            "optimizer": "adam-local",
            "num_train_seeds": int(self.train_seed_ids.numel()),
            "seed_base": self.seed_base,
            **self.cost_options,
            **({"static_inputs": self._static_inputs.receipt()} if self._static_inputs is not None else {}),
            **(
                {"numerical_failure_protocol": self.numerical_failure_protocol}
                if self.numerical_failure_protocol is not None
                else {}
            ),
        }

    @native_scope("candidate_setup", config_attr="profile_config")
    def begin_candidate(
        self, instance_id: str, arch_spec: Dict[str, Any], init_state: Dict[str, torch.Tensor]
    ) -> Dict[str, Any]:
        if self._static_inputs is not None:
            self._static_inputs.check_identity(self.full_x, self.full_y, self.device)
            self._static_inputs.reuse_count += 1
        normalized = validate_arch_spec(arch_spec)
        self.instance_id = str(instance_id)
        self.arch_spec = normalized
        self.schema_digest = model_schema_digest(normalized)
        self.model = ModelBuilder.build_model(
            normalized, self.input_dim, self.num_classes, {"hidden_dropout": self.hidden_dropout}
        ).to(self.device)
        if init_state is not None:
            self.model.load_state_dict_neutral(init_state)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        self.epoch_index = 0
        self.step_counter = 0
        self._generation = -1
        self._last_refresh_step = -1
        self._reset_cache()
        self.eval_count = 0
        self._wait_events = []
        self._consumed_generations = {}
        self._step_intervals = []
        self._compute_intervals = []
        self._refresh_generations_published = 0
        self._refresh_node_exposures = 0
        self._refresh_receipts = []
        self._accepted_messages = 0
        self._rejected_messages = 0
        self._pending_publishes = []
        self._deferred_publishes_flushed = 0
        self._validated_versions = {}
        self._delivery_counts = dict(queries=0, unchanged=0, full=0, applied=0, rejected=0, logical_payload_bytes=0)
        return {
            "worker_id": self.worker_id,
            "instance": self.instance_id,
            "schema_digest": self.schema_digest,
            "hidden_dims": [self.model.hidden1, self.model.hidden2],
            "num_parameters": sum((p.numel() for p in self.model.parameters())),
            "num_train_seeds": int(self.train_seed_ids.numel()),
            **({"static_inputs": self._static_inputs.receipt()} if self._static_inputs is not None else {}),
        }

    def current_arch(self) -> Dict[str, Any]:
        if self.arch_spec is None:
            raise RuntimeError("无活跃候选")
        return self.arch_spec

    def current_digest(self) -> str:
        if self.schema_digest is None:
            raise RuntimeError("无活跃候选")
        return self.schema_digest

    def continue_candidate(self, instance_id: str) -> Dict[str, Any]:
        if self.instance_id != instance_id or self.model is None:
            raise RuntimeError(f"continue_candidate: 当前候选 {self.instance_id!r} 与请求 {instance_id!r} 不符")
        return {
            "worker_id": self.worker_id,
            "instance": self.instance_id,
            "step_counter": self.step_counter,
            "epoch_index": self.epoch_index,
            "adam_state_present": bool(self.optimizer is not None and self.optimizer.state),
        }

    def _reset_cache(self) -> None:
        incoming = {
            src: self.topology.incoming_boundary(src) for src in range(self.num_workers) if src != self.worker_id
        }
        hidden1 = self.model.hidden1 if self.model is not None else None
        if self.cache_index_reuse:
            for source, ids in incoming.items():
                if ids.numel() and (
                    int(ids.min()) < 0
                    or int(ids.max()) >= self.num_global_nodes
                    or (not bool((self.partition_assignment[ids] == source).all()))
                    or (not torch.equal(ids, torch.unique(ids)))
                ):
                    raise H1CacheContractError("PG topology incoming IDs/ownership invalid")
        self.cache = H1BoundaryCache(self.worker_id, incoming, hidden1, ema_alpha=self.ema_alpha)
        self._topology_identity = self._static_topology_identity()
        self._steps_on_generation = {src: 0 for src in self.cache.expected_sources()}

    def _static_topology_identity(self):
        return (
            id(self.topology),
            tensor_identity(self.partition_assignment),
            tensor_identity(self.full_edge_index),
            self.worker_id,
            self.num_workers,
        )

    def load_aggregated_state(self, state: Dict[str, torch.Tensor], model_version: int) -> Dict[str, Any]:
        if self.model is None:
            raise RuntimeError("load_aggregated_state: 无活跃候选")
        self.model.load_state_dict_neutral(state)
        self.epoch_index = int(model_version)
        return {
            "worker_id": self.worker_id,
            "model_version": int(model_version),
            "adam_retained": True,
            "step_counter": self.step_counter,
        }

    def _reset_timing(self) -> None:
        for key in TIMING_KEYS:
            self.timing[key] = 0.0

    def _add(self, key: str, amount: float) -> None:
        self.timing[key] += float(amount)

    @native_scope("train_epoch", config_attr="profile_config")
    def train_epoch(self, steps_per_epoch: Optional[int] = None) -> Dict[str, Any]:
        try:
            return self._train_epoch_impl(steps_per_epoch)
        except PipeGCNWorkerCancelled as exc:
            exc.epoch_work = {
                "worker_id": int(self.worker_id),
                "completed_batches": int(self._epoch_batches),
                "seed_exposures": int(self._epoch_seeds),
            }
            raise
        finally:
            close_neighbor_loader(self._epoch_loader)
            self._epoch_loader = None

    def _train_epoch_impl(self, steps_per_epoch: Optional[int] = None) -> Dict[str, Any]:
        if self.model is None or self.instance_id is None:
            raise RuntimeError("train_epoch: 无活跃候选（先 begin_candidate）")
        self._reset_timing()
        delivery_before = dict(self._delivery_counts)
        refresh_pub_count_before = self._refresh_generations_published
        refresh_exposure_before = self._refresh_node_exposures
        refresh_receipt_before = len(self._refresh_receipts)
        compute_intervals_before = len(self._compute_intervals)
        step_intervals_before = len(self._step_intervals)
        wait_events_before = len(self._wait_events)
        consumed_before = {source: len(rows) for source, rows in self._consumed_generations.items()}
        epoch = self.epoch_index
        n_seeds_total = 0
        n_steps = 0
        batch_seed_counts: List[int] = []
        self._epoch_batches = 0
        self._epoch_seeds = 0
        self._cold_start(epoch)
        loader_iter = None
        planned_batches = 0
        if self.train_seed_ids.numel() > 0:
            t0 = self.clock()
            sample_seed = self._epoch_sample_seed(epoch)
            loader_rng = self._loader_rng_kwargs(sample_seed)
            loader = native_call(
                "DATA",
                "loader_build",
                self._make_train_loader,
                self._loader_graph,
                cuda=False,
                num_neighbors=list(self.fan_out),
                input_nodes=self._input_mask,
                batch_size=self.batch_size,
                shuffle=True,
                **loader_rng,
            )
            self._epoch_loader = loader
            planned_batches = len(loader)
            loader_iter = iter(loader)
            self._add("loader_init", self.clock() - t0)
        truncated = False
        while loader_iter is not None:
            if steps_per_epoch is not None and n_steps >= int(steps_per_epoch):
                truncated = planned_batches > int(steps_per_epoch)
                break
            t0 = self.clock()
            try:
                batch = native_call("DATA", "loader_next", next, loader_iter, cuda=False)
            except StopIteration:
                break
            self._add("sampling", self.clock() - t0)
            step_out = self._train_one_batch(epoch, batch)
            n_seeds_total += step_out["batch_seeds"]
            batch_seed_counts.append(step_out["batch_seeds"])
            n_steps += 1
        if self.numerical_failure_protocol is not None:
            bad = [
                k
                for k, v in self.model.state_dict_neutral().items()
                if torch.is_floating_point(v) and (not bool(torch.isfinite(v).all()))
            ]
            if bad:
                raise CandidateNumericalFailure(
                    f"worker {self.worker_id} epoch {epoch} 末态含 NaN/Inf: {bad[:4]}",
                    detail=self._failure_detail(NON_FINITE_STATE, f"pipegcn_worker_epoch{epoch}_end_state"),
                )
        self._flush_pending_publishes(reason="epoch_end")
        self._publish_refresh(epoch, terminal=True)
        receipt = DoneReceipt(self.instance_id, epoch, self._generation, self.step_counter)
        if self.mailbox is not None:
            self.mailbox.mark_done(self.worker_id, receipt)
        self.epoch_index = epoch + 1
        return {
            "worker_id": self.worker_id,
            "instance": self.instance_id,
            "epoch": epoch,
            "n_seeds": n_seeds_total,
            "n_steps": n_steps,
            "planned_batches": planned_batches,
            "truncated": truncated,
            "batch_seed_counts": batch_seed_counts,
            "step_counter": self.step_counter,
            "state": self.model.state_dict_neutral(),
            "timing": dict(self.timing),
            "cache_stats": self.cache.stats() if self.cache else {},
            **(
                {
                    "snapshot_delivery": {
                        **{k: v - delivery_before[k] for k, v in self._delivery_counts.items()},
                        "protocol": "conditional_v1",
                        "payload_byte_semantics": "logical_tensor_bytes_not_network",
                    }
                }
                if self.snapshot_delivery == "conditional_v1"
                else {}
            ),
            **({"cache_index_reset": self._cache_reset_receipt} if self.cache_index_reuse else {}),
            "record_semantics": "epoch_delta_v1",
            "wait_events": self._wait_events[wait_events_before:],
            "step_intervals": self._step_intervals[step_intervals_before:],
            "compute_intervals": self._compute_intervals[compute_intervals_before:],
            "consumed_generations": {k: v[consumed_before.get(k, 0) :] for k, v in self._consumed_generations.items()},
            "refresh_generations_published": self._refresh_generations_published - refresh_pub_count_before,
            "refresh_node_exposures": self._refresh_node_exposures - refresh_exposure_before,
            "refresh_receipts": list(self._refresh_receipts[refresh_receipt_before:]),
            "eval_count_this_call": 0,
            "sample_seed": self._epoch_sample_seed(epoch),
        }

    def _epoch_sample_seed(self, epoch: int) -> int:
        digest = hashlib.sha256(f"{self.instance_id}|{epoch}|{self.worker_id}|train".encode("utf-8")).hexdigest()
        return (int(digest[:8], 16) + self.seed_base) % (2**31 - 1)

    def _refresh_sample_seed(self, epoch: int, generation: int) -> int:
        digest = hashlib.sha256(
            f"{self.instance_id}|{epoch}|{self.worker_id}|refresh|{generation}".encode("utf-8")
        ).hexdigest()
        return (int(digest[:8], 16) + self.seed_base) % (2**31 - 1)

    @native_timed(None, "cold_start")
    def _cold_start(self, epoch: int) -> None:
        if self.cache is None or self.model is None:
            raise RuntimeError("cold_start requires an initialized candidate/cache")
        t0 = self.clock()
        self._validated_versions = {}
        incoming = {
            src: self.topology.incoming_boundary(src) for src in range(self.num_workers) if src != self.worker_id
        }
        if self.cache_index_reuse:
            if self._topology_identity != self._static_topology_identity():
                raise H1CacheContractError("PG topology/ownership changed; recreate worker")
            begin = time.perf_counter()
            same = self.cache.matches_topology(incoming, self.model.hidden1, self.ema_alpha)
            if same:
                native_call("DATA", "cache_dynamic_reset", self.cache.reset_for_new_epoch, cuda=False)
            else:
                native_call("SETUP", "cache_index_rebuild", self._reset_cache, cuda=False)
            self._cache_reset_receipt = {"indexes_reused": same, "reset_seconds": time.perf_counter() - begin}
        else:
            self.cache.reset_for_new_epoch(incoming)
        self._steps_on_generation = {src: 0 for src in self.cache.expected_sources()}
        self._generation = -1
        self._last_refresh_step = self.step_counter
        self._publish_refresh(epoch, terminal=False)
        if self.cache.has_sources() and self.mailbox is not None:
            self._pump_wait(
                lambda: self.cache.all_sources_valid(),
                f"cold-start-epoch-{epoch}",
                sources=list(self.cache.expected_sources()),
            )
        self._add("cold_start", self.clock() - t0)

    def _needs_refresh_from(self, source: int, progress_map: Dict[int, int]) -> Tuple[bool, str]:
        if self.cache is None or not self.cache.is_valid(source):
            return (True, "invalid")
        if self.cache.is_terminal(source) and self._done_matches(source):
            return (False, "terminal-done-exempt")
        if self.cache.is_terminal(source):
            return (True, "terminal-without-done")
        age = int(progress_map.get(source, 0)) - self.cache.source_step(source)
        if age > self.staleness_step_limit:
            return (True, f"source-age-{age}")
        if self._steps_on_generation.get(source, 0) >= self.staleness_step_limit:
            return (True, f"local-consumption-{self._steps_on_generation[source]}")
        return (False, "fresh")

    def _done_matches(self, source: int) -> bool:
        if self.mailbox is None or self.instance_id is None:
            return False
        receipt = self.mailbox.done_map().get(int(source))
        if receipt is None:
            return False
        return (
            receipt.candidate_instance == self.instance_id
            and int(receipt.epoch) == int(self.epoch_index)
            and (int(receipt.generation) == self.cache.generation(source))
            and (int(receipt.source_step) == int(self.cache.source_step(source)))
        )

    def _check_freshness(self) -> None:
        if self.cache is None or not self.cache.has_sources() or self.mailbox is None:
            return
        progress_map = self.mailbox.progress_map()
        stale = []
        for source in self.cache.expected_sources():
            needs, reason = self._needs_refresh_from(source, progress_map)
            if needs:
                stale.append((source, reason))
        if not stale:
            return
        for source, reason in stale:
            if reason != "terminal-without-done":
                self.mailbox.request_refresh(self.worker_id, source, self.instance_id, epoch=self.epoch_index)
        needed_sources = [s for s, _ in stale]
        self._pump_wait(
            lambda: all((not self._needs_refresh_from(s, self.mailbox.progress_map())[0] for s in needed_sources)),
            f"stale:{','.join((f'{s}:{r}' for s, r in stale))}",
            sources=needed_sources,
        )

    @native_timed("COMM/SYNC", "bounded_wait")
    def _pump_wait(self, predicate: Callable[[], bool], context: str, sources: Optional[List[int]] = None) -> None:
        if self.mailbox is None:
            return
        entered_at = self.clock()
        if hasattr(self.mailbox, "set_wait_deadline"):
            self.mailbox.set_wait_deadline(entered_at + self.wait_timeout_seconds)
        try:
            self._flush_pending_publishes(reason="wait_entry")
            self._maybe_publish_refresh_due()
            while True:
                cancel = self.mailbox.cancel_reason()
                if cancel is not None:
                    raise PipeGCNWorkerCancelled(f"worker {self.worker_id}: {cancel}")
                self._poll_and_apply_snapshots()
                if predicate():
                    self._record_wait(context, self.clock() - entered_at, resolved=True)
                    return
                self._serve_refresh_requests()
                if self.clock() - entered_at >= self.wait_timeout_seconds:
                    self._record_wait(context, self.clock() - entered_at, resolved=False)
                    raise PipeGCNWaitTimeout(
                        f"worker {self.worker_id} 等待有效更新超时（{self.wait_timeout_seconds}s）: {context}"
                    )
                self.sleep_fn()
        finally:
            if hasattr(self.mailbox, "set_wait_deadline"):
                self.mailbox.set_wait_deadline(None)

    def _record_wait(self, context: str, waited: float, resolved: bool) -> None:
        self._wait_events.append(
            {
                "worker_id": self.worker_id,
                "context": context,
                "waited_seconds": waited,
                "resolved": resolved,
                "at": self.clock(),
            }
        )
        self._add("wait", waited)

    def _poll_and_apply_snapshots(self) -> None:
        category = None if self.snapshot_delivery == "conditional_v1" else "COMM/SYNC"
        return native_call(category, "cache_pull_apply", self._poll_snapshots_impl, cuda=False)

    def _poll_snapshots_impl(self) -> None:
        if self.mailbox is None or self.cache is None or self.instance_id is None:
            return
        t0 = self.clock()
        for source in self.cache.expected_sources():
            conditional = self.snapshot_delivery == "conditional_v1"
            watermark = self._validated_versions.get(source)
            if conditional:
                self._delivery_counts["queries"] += 1
            snap = (
                native_call(
                    "COMM/SYNC",
                    "snapshot_rpc_wait_deserialize",
                    self.mailbox.latest_if_changed,
                    self.worker_id,
                    source,
                    self.instance_id,
                    self.epoch_index,
                    watermark,
                    cuda=False,
                )
                if conditional
                else self.mailbox.latest(self.worker_id, source, self.instance_id, self.epoch_index)
            )
            if snap is None:
                continue
            if isinstance(snap, SnapshotUnchanged):
                if (
                    not conditional
                    or watermark is None
                    or snap.version != watermark
                    or (not self.cache.is_valid(source))
                    or (watermark.meta.key() != (self.instance_id, self.epoch_index))
                    or (watermark.meta.source_worker != source)
                    or (watermark.target != self.worker_id)
                    or (watermark.meta.schema_digest != self.schema_digest)
                    or (watermark.meta.generation != self.cache.generation(source))
                    or (watermark.meta.source_step != self.cache.source_step(source))
                    or (watermark.meta.terminal != self.cache.is_terminal(source))
                ):
                    self._delivery_counts["rejected"] += 1
                    raise H1CacheContractError("unverified conditional snapshot response")
                self._delivery_counts["unchanged"] += 1
                continue
            if conditional:
                self._delivery_counts["full"] += 1
                self._delivery_counts["logical_payload_bytes"] += (
                    snap.global_ids.numel() * snap.global_ids.element_size() + snap.h1.numel() * snap.h1.element_size()
                )
            version = snap.delivery_version
            if (
                snap.meta.schema_digest != self.schema_digest
                or int(snap.meta.source_worker) != int(source)
                or snap.meta.key() != (self.instance_id, self.epoch_index)
            ):
                self._rejected_messages += 1
                if conditional:
                    self._delivery_counts["rejected"] += 1
                continue
            if conditional and (version is None or version.meta != snap.meta or version.target != self.worker_id):
                self._delivery_counts["rejected"] += 1
                raise H1CacheContractError("conditional full snapshot lacks bound publication version")
            try:
                accepted, reason = (
                    native_call(
                        "COMM/SYNC",
                        "snapshot_validate_ema",
                        self.cache.apply_snapshot,
                        source,
                        snap.global_ids,
                        snap.h1,
                        snap.meta.generation,
                        snap.meta.source_step,
                        snap.meta.terminal,
                        cuda=False,
                        validate_finite=True,
                    )
                    if conditional
                    else self.cache.apply_snapshot(
                        source,
                        snap.global_ids,
                        snap.h1,
                        snap.meta.generation,
                        snap.meta.source_step,
                        snap.meta.terminal,
                    )
                )
            except H1CacheContractError:
                if conditional:
                    self._delivery_counts["rejected"] += 1
                raise
            if accepted:
                self._accepted_messages += 1
                if conditional:
                    self._delivery_counts["applied"] += 1
                self._steps_on_generation[source] = 0
                if conditional:
                    self._validated_versions[source] = version
            else:
                self._rejected_messages += 1
                if conditional:
                    self._delivery_counts["rejected"] += 1
        self._add("comm_pull", self.clock() - t0)

    def _maybe_publish_refresh_due(self, defer: bool = False) -> None:
        if self.mailbox is None or self.instance_id is None:
            return
        if self.step_counter - self._last_refresh_step >= self.refresh_interval_steps:
            self._publish_refresh(self.epoch_index, terminal=False, defer=defer)

    @native_timed(None, "service_refresh")
    def _serve_refresh_requests(self) -> None:
        if self.mailbox is None or self.instance_id is None:
            return
        t0 = self.clock()
        requests = self.mailbox.take_requests(self.worker_id, self.instance_id, epoch=self.epoch_index)
        if requests:
            self._publish_refresh(self.epoch_index, terminal=False)
        self._add("service_refresh", self.clock() - t0)

    @native_timed("COMM/SYNC", "publish_flush")
    def _flush_pending_publishes(self, reason: str = "") -> None:
        if not self._pending_publishes or self.mailbox is None:
            return
        t0 = self.clock()
        for target, snapshot in self._pending_publishes:
            self.mailbox.publish(self.worker_id, target, snapshot)
        self._deferred_publishes_flushed += len(self._pending_publishes)
        self._pending_publishes = []
        self._add("refresh_publish", self.clock() - t0)

    def _threaded_cpu(self) -> bool:
        return self.device.type == "cpu" and threading.current_thread() is not threading.main_thread()

    def _loader_rng_kwargs(self, sample_seed: int) -> Dict[str, Any]:
        if self._threaded_cpu():
            return {"generator": torch.Generator(device="cpu").manual_seed(sample_seed)}
        torch.manual_seed(sample_seed)
        return {}

    @native_timed(None, "boundary_refresh")
    def _publish_refresh(self, epoch: int, terminal: bool, defer: bool = False) -> Dict[str, Any]:
        try:
            return self._publish_refresh_impl(epoch, terminal, defer)
        finally:
            close_neighbor_loader(self._refresh_loader)
            self._refresh_loader = None

    def _publish_refresh_impl(self, epoch: int, terminal: bool, defer: bool = False) -> dict[str, Any]:
        if self.mailbox is None or self.instance_id is None:
            return {"published": False, "reason": "no-mailbox"}
        t0 = self.clock()
        self._generation += 1
        generation = self._generation
        boundary_ids = self.topology.all_outgoing_ids()
        sample_seed = self._refresh_sample_seed(epoch, generation)
        if boundary_ids.numel() > 0:
            rng_scope = (
                nullcontext()
                if self._threaded_cpu()
                else torch.random.fork_rng(devices=[] if self.device.type == "cpu" else [self.device])
            )
            with rng_scope:
                loader_rng = self._loader_rng_kwargs(sample_seed)
                refresh_loader = native_call(
                    "DATA",
                    "refresh_loader_build",
                    self._make_refresh_loader,
                    self._loader_graph,
                    cuda=False,
                    num_neighbors=[self.fan_out[1]],
                    input_nodes=boundary_ids,
                    batch_size=self.refresh_chunk,
                    shuffle=False,
                    **loader_rng,
                )
                self._refresh_loader = refresh_loader
                rows: List[torch.Tensor] = []
                self.model.eval()
                with torch.no_grad():
                    for batch in native_batches(refresh_loader):
                        x_block, _ = self._index_inputs(batch.n_id, refresh=True)
                        edge_block = native_call("DATA", "refresh_edge_transfer", batch.edge_index.to, self.device)
                        h1 = native_call(
                            "COMM/SYNC",
                            "refresh_export",
                            lambda value: value.detach().cpu(),
                            native_call("COMPUTE", "refresh_forward", self.model.encode_layer1, x_block, edge_block),
                        )
                        rows.append(h1[: int(batch.batch_size)])
                self.model.train()
            h1_all = torch.cat(rows, dim=0)
            if self.numerical_failure_protocol is not None and (not bool(torch.isfinite(h1_all).all())):
                raise CandidateNumericalFailure(
                    f"worker {self.worker_id} 刷新代 h1 含 NaN/Inf（epoch {epoch} generation {generation}）",
                    detail=self._failure_detail(NON_FINITE_STATE, f"pipegcn_worker_epoch{epoch}_refresh_h1"),
                )
            if h1_all.size(0) != boundary_ids.numel():
                raise RuntimeError(f"刷新代不完整：期望 {boundary_ids.numel()} 行，实得 {h1_all.size(0)} 行")
            del rows
        else:
            h1_all = torch.empty(0, self.model.hidden1)
        t1 = self.clock()
        meta = build_snapshot_meta(
            self.instance_id, epoch, self.worker_id, self.step_counter, generation, self.schema_digest, terminal
        )
        for target in range(self.num_workers):
            if target == self.worker_id:
                continue
            row_index = self.topology.outgoing_row_index(target)
            snapshot = H1Snapshot(
                meta=meta,
                global_ids=self.topology.outgoing_boundary(target).clone(),
                h1=h1_all[row_index].clone() if row_index.numel() > 0 else torch.empty(0, self.model.hidden1),
                publish_submitted_at=t1,
            )
            if defer:
                self._pending_publishes.append((target, snapshot))
            else:
                self.mailbox.publish(self.worker_id, target, snapshot)
        self._add("refresh_compute", t1 - t0)
        self._add("refresh_publish", self.clock() - t1)
        self._last_refresh_step = self.step_counter
        self._refresh_generations_published += 1
        self._refresh_node_exposures += int(boundary_ids.numel())
        receipt = {
            "generation": generation,
            "terminal": terminal,
            "epoch": epoch,
            "nodes": int(boundary_ids.numel()),
            "sample_seed": sample_seed,
            "source_step": self.step_counter,
            **(
                {"sample_seed_scope": "loader_only; native_neighbors_use_shared_process_rng"}
                if self._threaded_cpu()
                else {}
            ),
        }
        self._refresh_receipts.append(receipt)
        return {"published": True, **receipt}

    def _train_one_batch(self, epoch: int, batch: Data) -> Dict[str, Any]:
        t_step = self.clock()
        if self.mailbox is not None:
            cancel = self.mailbox.cancel_reason()
            if cancel is not None:
                raise PipeGCNWorkerCancelled(f"worker {self.worker_id}: {cancel}")
        self._poll_and_apply_snapshots()
        self._check_freshness()
        bs = int(batch.batch_size)
        n_id = batch.n_id
        t0 = self.clock()
        x_block, y_seeds = self._index_inputs(n_id, bs)
        if y_seeds is None:
            raise RuntimeError("training indexer omitted supervised seeds")
        edge_index = native_call("DATA", "edge_transfer", batch.edge_index.to, self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self._add("data_transfer", self.clock() - t0)
        owner_row = self.partition_assignment[n_id].to(self.device)
        src, dst = (edge_index[0], edge_index[1])
        dst_local = owner_row[dst] == self.worker_id
        consume_mask = torch.zeros(n_id.numel(), dtype=torch.bool, device=self.device)
        if int(dst_local.sum()) > 0:
            remote_sources = torch.unique(src[dst_local])
            consume_mask[remote_sources] = True
        consume_mask &= owner_row != self.worker_id
        self._flush_pending_publishes()
        t_compute = self.clock()
        t0 = self.clock()
        if self.step_hook is not None:
            self.step_hook()
        self.model.train()
        self.optimizer.zero_grad()
        h1 = native_call("COMPUTE", "encode_layer1", self.model.encode_layer1, x_block, edge_index)
        gathered_sources: List[int] = []
        if bool(consume_mask.any()):
            cached_rows, owner_of_row = native_call(
                "COMM/SYNC", "cache_gather", self.cache.gather, n_id[consume_mask.cpu()], cuda=False
            )
            h1 = native_call("COMM/SYNC", "activation_clone", h1.clone)
            native_call(
                "COMM/SYNC",
                "cache_install",
                h1.__setitem__,
                consume_mask,
                native_call("COMM/SYNC", "cache_transfer", cached_rows.to, self.device),
            )
            gathered_sources = sorted({int(o) for o in owner_of_row.tolist() if o >= 0})
        out = native_call("COMPUTE", "decode_layer2", self.model.decode_layer2, h1, edge_index)
        loss = native_call("COMPUTE", "loss", F.cross_entropy, out[:bs], y_seeds)
        self._add("forward", self.clock() - t0)
        if not bool(torch.isfinite(loss.detach()).all()):
            raise CandidateNumericalFailure(
                f"worker {self.worker_id} 非有限 loss（{float(loss.detach())}）于 epoch {epoch} step {self.step_counter + 1}（backward/step 前）",
                detail=self._failure_detail(NON_FINITE_LOSS, f"pipegcn_worker_epoch{epoch}_before_backward"),
            )
        t0 = self.clock()
        native_call("COMPUTE", "backward", loss.backward)
        self._add("backward", self.clock() - t0)
        self._compute_intervals.append((self.step_counter + 1, t_compute, self.clock(), self.instance_id))
        t0 = self.clock()
        native_call("UPDATE", "optimizer_step", self.optimizer.step)
        self._add("optimizer", self.clock() - t0)
        self._epoch_batches += 1
        self._epoch_seeds += bs
        self.step_counter += 1
        if self.mailbox is not None:
            self.mailbox.set_progress(self.worker_id, self.step_counter, self.instance_id)
        for source in self.cache.expected_sources():
            if not self.cache.is_terminal(source):
                self._steps_on_generation[source] = self._steps_on_generation.get(source, 0) + 1
            if source in gathered_sources:
                self._consumed_generations.setdefault(source, []).append(
                    (self.step_counter, self.cache.generation(source), self.epoch_index, self.instance_id)
                )
        self._maybe_publish_refresh_due(defer=True)
        self._serve_refresh_requests()
        self._step_intervals.append((self.step_counter, t_step, self.clock()))
        return {"batch_seeds": bs, "loss": float(loss.item()), "step": self.step_counter}

    def _failure_detail(self, kind: str, location: str) -> Dict[str, Any]:
        return {
            "kind": kind,
            "worker_id": int(self.worker_id),
            "instance": self.instance_id,
            "location": location,
            "completed_batches": int(self._epoch_batches),
            "seed_exposures": int(self._epoch_seeds),
            "step_counter": int(self.step_counter),
        }

    def worker_summary(self) -> Dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "effective_config": self.effective_config(),
            "topology_stats": self.topology.stats(),
            "accepted_messages": self._accepted_messages,
            "rejected_messages": self._rejected_messages,
            "refresh_generations_published": self._refresh_generations_published,
            "refresh_node_exposures": self._refresh_node_exposures,
            "refresh_receipts": list(self._refresh_receipts),
            "pending_publishes": len(self._pending_publishes),
            "deferred_publishes_flushed": self._deferred_publishes_flushed,
            "eval_count": self.eval_count,
        }
