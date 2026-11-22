from __future__ import annotations
import hashlib
import json
import random
from collections.abc import Mapping
from typing import Any
from swiftgnas.controllers.base import Proposal
from swiftgnas.controllers.param_search import sample_params_for_node
from swiftgnas.ir.cost import CalibrationResult, GraphStats, dag_cost
from swiftgnas.ir.dag import DagSpec, ResolvedDag, ResolvedDagNode
from swiftgnas.ir.dag.resolver import DAGNodeResolver
from swiftgnas.ir.identity import structure_fingerprint
from swiftgnas.ir.registry import RegistryData
from swiftgnas.search.candidate import Candidate, PrefixSpec, Profile

COMPUTE_BEARING_OPS = frozenset(
    {"gcn", "gat", "sym-gat", "linear", "transformer-conv", "sage", "gin", "cheb", "skip", "appnp", "gcn2"}
)
INPUT_FINGERPRINT = "__input__"
STRICT_EQUIVALENT_OPS = frozenset({"none"})
COMMUTATIVE_MERGES = frozenset({"sum"})


def generate_candidates(
    *,
    arm: str,
    template: DagSpec,
    registry: RegistryData,
    group_count: int,
    oversample_m: int,
    prefix_depth: int,
    worker_count: int,
    cohort_count: int,
    graph_stats: GraphStats,
    input_dim: int,
    strategy: str,
    calibration: CalibrationResult | None,
    seed: int,
    replay_pool_size: int,
    fixed_prefix_ops: Mapping[str, str] | None = None,
    fixed_prefix_ops_by_round: list[Mapping[str, str]] | None = None,
    prefix_bank: list[Mapping[str, ResolvedDagNode]] | None = None,
) -> list[Candidate]:
    if fixed_prefix_ops_by_round is not None and len(fixed_prefix_ops_by_round) < group_count:
        raise ValueError(
            f"fixed_prefix_ops_by_round len {len(fixed_prefix_ops_by_round)} < group_count {group_count}; need one mapping per round"
        )
    if prefix_bank is not None and group_count != len(prefix_bank):
        raise ValueError(
            f"group_count ({group_count}) must equal len(prefix_bank) ({len(prefix_bank)}) when prefix_bank is given"
        )
    rng = random.Random(seed)
    resolver = DAGNodeResolver(registry)
    candidates: list[Candidate] = []
    proposal_counter = 0
    replay_prefixes = []
    if arm == "prefix_lock_replay":
        replay_prefixes = [
            _sample_prefix_spec(
                template=template,
                registry=registry,
                resolver=resolver,
                rng=rng,
                prefix_depth=prefix_depth,
                graph_stats=graph_stats,
                input_dim=input_dim,
                strategy=strategy,
                calibration=calibration,
            )
            for _ in range(max(replay_pool_size, cohort_count))
        ]
    for round_id in range(group_count):
        round_candidates: list[Candidate] = []
        cohort_sizes = _allocate(oversample_m, 1 if arm == "passive_random" else cohort_count)
        for cohort_id, cohort_m in enumerate(cohort_sizes):
            worker_id = cohort_id % max(worker_count, 1)
            fixed_prefix: dict[str, ResolvedDagNode] | None = None
            if arm == "passive_random":
                pass
            elif arm == "prefix_lock_replay":
                fixed_prefix = dict(replay_prefixes[(round_id * cohort_count + cohort_id) % len(replay_prefixes)])
            elif prefix_bank is not None:
                fixed_prefix = dict(prefix_bank[round_id % len(prefix_bank)])
            else:
                round_fixed_ops = (
                    fixed_prefix_ops_by_round[round_id] if fixed_prefix_ops_by_round is not None else fixed_prefix_ops
                )
                anchor = _sample_dag(template, registry, resolver, rng, fixed_nodes=None, fixed_ops=round_fixed_ops)
                anchor_profile = _profile(
                    anchor,
                    graph_stats=graph_stats,
                    input_dim=input_dim,
                    strategy=strategy,
                    calibration=calibration,
                    registry=registry,
                )
                anchor_prefix = _prefix_from_dag(anchor, anchor_profile, prefix_depth=prefix_depth, input_dim=input_dim)
                fixed_prefix = {node.id: node for node in anchor.nodes if node.id in anchor_prefix.node_ids}
                if arm == "prefix_lock_random":
                    proposal_counter += 1
                    round_candidates.append(
                        _candidate_from_dag(
                            anchor,
                            proposal_id=f"p2-{arm}-{proposal_counter:08d}",
                            round_id=round_id,
                            cohort_id=cohort_id,
                            worker_id=worker_id,
                            arm=arm,
                            prefix_depth=prefix_depth,
                            graph_stats=graph_stats,
                            input_dim=input_dim,
                            strategy=strategy,
                            calibration=calibration,
                            registry=registry,
                        )
                    )
                    cohort_m -= 1
            for _ in range(max(cohort_m, 0)):
                proposal_counter += 1
                dag = _sample_dag(template, registry, resolver, rng, fixed_nodes=fixed_prefix)
                round_candidates.append(
                    _candidate_from_dag(
                        dag,
                        proposal_id=f"p2-{arm}-{proposal_counter:08d}",
                        round_id=round_id,
                        cohort_id=cohort_id,
                        worker_id=worker_id,
                        arm=arm,
                        prefix_depth=prefix_depth,
                        graph_stats=graph_stats,
                        input_dim=input_dim,
                        strategy=strategy,
                        calibration=calibration,
                        registry=registry,
                    )
                )
        candidates.extend(round_candidates)
    return candidates


def build_prefix_bank(
    *,
    template: DagSpec,
    registry: RegistryData,
    prefix_ops: list[str],
    prefix_depth: int,
    graph_stats: GraphStats,
    input_dim: int,
    strategy: str,
    calibration: CalibrationResult | None,
    seed: int = 0,
) -> list[dict[str, ResolvedDagNode]]:
    if not prefix_ops:
        raise ValueError("prefix_ops must be a non-empty list")
    rng = random.Random(seed)
    resolver = DAGNodeResolver(registry)
    probe_dag = _sample_dag(template, registry, resolver, rng, fixed_nodes=None)
    probe_profile = _profile(
        probe_dag,
        graph_stats=graph_stats,
        input_dim=input_dim,
        strategy=strategy,
        calibration=calibration,
        registry=registry,
    )
    probe_prefix = _prefix_from_dag(probe_dag, probe_profile, prefix_depth=prefix_depth, input_dim=input_dim)
    prefix_node_ids = list(probe_prefix.node_ids)
    if not prefix_node_ids:
        raise ValueError("prefix extraction produced an empty prefix for the probe dag")
    bank: list[dict[str, ResolvedDagNode]] = []
    for op in prefix_ops:
        fixed_ops_for_op: dict[str, str] = {}
        for nid in prefix_node_ids:
            node = template.node_by_id(nid)
            allowed = getattr(node, "op_search_space", None)
            if allowed is None or op in allowed:
                fixed_ops_for_op[nid] = op
        if not fixed_ops_for_op:
            raise ValueError(
                f"bank op {op!r} matches no prefix node's search space (prefix nodes: {prefix_node_ids!r})"
            )
        dag = _sample_dag(template, registry, resolver, rng, fixed_nodes=None, fixed_ops=fixed_ops_for_op)
        entry = {node.id: node for node in dag.nodes if node.id in prefix_node_ids}
        bank.append(entry)
    return bank


def _sample_prefix_spec(
    *,
    template: DagSpec,
    registry: RegistryData,
    resolver: DAGNodeResolver,
    rng: random.Random,
    prefix_depth: int,
    graph_stats: GraphStats,
    input_dim: int,
    strategy: str,
    calibration: CalibrationResult | None,
) -> tuple[tuple[str, ResolvedDagNode], ...]:
    dag = _sample_dag(template, registry, resolver, rng, fixed_nodes=None)
    profile = _profile(
        dag, graph_stats=graph_stats, input_dim=input_dim, strategy=strategy, calibration=calibration, registry=registry
    )
    prefix = _prefix_from_dag(dag, profile, prefix_depth=prefix_depth, input_dim=input_dim)
    return tuple(((node.id, node) for node in dag.nodes if node.id in prefix.node_ids))


def _sample_dag(
    template: DagSpec,
    registry: RegistryData,
    resolver: DAGNodeResolver,
    rng: random.Random,
    *,
    fixed_nodes: Mapping[str, ResolvedDagNode] | None,
    fixed_ops: Mapping[str, str] | None = None,
) -> ResolvedDag:
    nodes: list[ResolvedDagNode] = []
    fixed_nodes = fixed_nodes or {}
    fixed_ops = fixed_ops or {}
    for node_id in template.topological_order():
        if node_id == template.input_node:
            continue
        if node_id in fixed_nodes:
            nodes.append(fixed_nodes[node_id])
            continue
        node = template.node_by_id(node_id)
        if node_id in fixed_ops:
            op_name = fixed_ops[node_id]
        else:
            op_name = _choose_op(node, registry, template, rng)
        op_def = registry.get_by_name(op_name, domain=template.domain)
        params = sample_params_for_node(op_def, node=node, rng=rng)
        merge = None
        if len(template.predecessors(node_id)) > 1:
            merge = rng.choice(list(node.fusion_search_spaces or ("sum",)))
        nodes.append(
            resolver.resolve_node(
                node,
                op_name=op_name,
                config=params,
                merge=merge,
                input_count=len(template.predecessors(node_id)),
                domain=template.domain,
            )
        )
    return ResolvedDag(template=template, nodes=tuple(nodes))


def _choose_op(node: Any, registry: RegistryData, template: DagSpec, rng: random.Random) -> str:
    node_type = node.fixed_attrs.get("node_type")
    if isinstance(node_type, str) and node_type and (node_type not in {"input", "unresolved"}):
        return registry.get_by_name(node_type, domain=template.domain).name
    if not node.op_search_space:
        raise ValueError(f"node {node.id} is missing op_search_space")
    return registry.get_by_name(rng.choice(list(node.op_search_space)), domain=template.domain).name


def _candidate_from_dag(
    dag: ResolvedDag,
    *,
    proposal_id: str,
    round_id: int,
    cohort_id: int,
    worker_id: int,
    arm: str,
    prefix_depth: int,
    graph_stats: GraphStats,
    input_dim: int,
    strategy: str,
    calibration: CalibrationResult | None,
    registry: RegistryData,
    proposal_metadata: Mapping[str, Any] | None = None,
) -> Candidate:
    _fingerprint, prefix_node_ids, _depth = runtime_prefix_identity(dag, prefix_depth=prefix_depth)
    _prefix_set = set(prefix_node_ids)
    _suffix_nodes = [node for node in dag.nodes if node.id not in _prefix_set]
    _suffix_op = _suffix_nodes[0].op_name if _suffix_nodes else None
    _prefix_node = (
        next((node for node in dag.nodes if node.id == prefix_node_ids[0]), None) if prefix_node_ids else None
    )
    _prefix_op = _prefix_node.op_name if _prefix_node is not None else None
    suffix_key = f"suffix:{_suffix_op}" if _suffix_op else None
    prefix_key = f"prefix:{_prefix_op}" if _prefix_op else None
    profile = _profile(
        dag,
        graph_stats=graph_stats,
        input_dim=input_dim,
        strategy=strategy,
        calibration=calibration,
        registry=registry,
        suffix_key=suffix_key,
        prefix_key=prefix_key,
    )
    prefix = _prefix_from_dag(dag, profile, prefix_depth=prefix_depth, input_dim=input_dim)
    suffix_nodes = [node for node in dag.nodes if node.id not in prefix.node_ids]
    suffix_signature = _hash_json(
        [
            {"id": node.id, "op": node.op_name, "params": _jsonable(dict(node.params)), "merge": node.merge}
            for node in suffix_nodes
        ]
    )
    metadata = {"controller": "p2-grouped", "arm": arm, "round_id": round_id, "cohort_id": cohort_id}
    if proposal_metadata:
        metadata.update(dict(proposal_metadata))
    proposal = Proposal(dag=dag, proposal_id=proposal_id, fingerprint=structure_fingerprint(dag), metadata=metadata)
    return Candidate(
        proposal=proposal,
        round_id=round_id,
        cohort_id=cohort_id,
        worker_id=worker_id,
        arm=arm,
        prefix=prefix,
        suffix_signature=suffix_signature,
        suffix_ops=tuple((node.op_name for node in suffix_nodes)),
        total_seconds=profile.total_seconds,
    )


def _profile(
    dag: ResolvedDag,
    *,
    graph_stats: GraphStats,
    input_dim: int,
    strategy: str,
    calibration: CalibrationResult | None,
    registry: RegistryData,
    suffix_key: str | None = None,
    prefix_key: str | None = None,
) -> Profile:
    cost_payload = resolved_dag_to_cost_dict(dag)
    proposal_cost = dag_cost(
        cost_payload, input_dim=input_dim, graph_stats=graph_stats, strategy=strategy, registry=registry
    )
    return Profile(
        total_seconds=_predict_seconds(proposal_cost.total, calibration, suffix_key, prefix_key),
        node_seconds={
            node.node_id: _predict_incremental_seconds(node.cost, calibration) for node in proposal_cost.nodes
        },
        output_dims={node_id: int(dim) for node_id, dim in proposal_cost.output_dims.items()},
        strict_hashes=canonical_hashes(dag, collapse_identity=True),
    )


def _prefix_from_dag(dag: ResolvedDag, profile: Profile, *, prefix_depth: int, input_dim: int) -> PrefixSpec:
    fingerprint, prefix_nodes, compute_depth = runtime_prefix_identity(dag, prefix_depth=prefix_depth)
    prefix_set = set(prefix_nodes)
    boundary_nodes = [
        node_id
        for node_id in prefix_nodes
        if any((successor not in prefix_set for successor in dag.template.successors(node_id)))
    ]
    if not boundary_nodes:
        boundary_nodes = [prefix_nodes[-1]]
    return PrefixSpec(
        fingerprint=fingerprint,
        node_ids=prefix_nodes,
        compute_depth=compute_depth,
        cost_seconds=sum((profile.node_seconds.get(node_id, 0.0) for node_id in prefix_nodes)),
        boundary_output_dims=tuple((int(profile.output_dims.get(node_id, input_dim)) for node_id in boundary_nodes)),
    )


def runtime_prefix_identity(dag: ResolvedDag, *, prefix_depth: int) -> tuple[str, tuple[str, ...], int]:
    by_node = {node.id: node for node in dag.nodes}
    prefix_nodes: list[str] = []
    for node_id in dag.template.topological_order():
        if node_id == dag.template.input_node or node_id not in by_node:
            continue
        closure = _ancestor_closure(dag, node_id)
        compute_depth = sum((1 for member in closure if by_node[member].op_name in COMPUTE_BEARING_OPS))
        if 0 < compute_depth <= prefix_depth:
            prefix_nodes.append(node_id)
    if not prefix_nodes:
        raise ValueError("prefix extraction produced an empty prefix")
    strict_hashes = canonical_hashes(dag, collapse_identity=True)
    fingerprint = _hash_json(
        {
            "prefix_depth": prefix_depth,
            "nodes": [{"id": node_id, "strict_hash": strict_hashes[node_id]} for node_id in prefix_nodes],
        }
    )
    compute_depth = sum((1 for node_id in prefix_nodes if by_node[node_id].op_name in COMPUTE_BEARING_OPS))
    return (fingerprint, tuple(prefix_nodes), compute_depth)


def resolved_dag_to_cost_dict(dag: Any) -> dict[str, Any]:
    return {
        "domain": dag.domain,
        "nodes": [
            {"id": node.id, "op_name": node.op_name, "params": dict(node.params), "merge": node.merge}
            for node in dag.nodes
        ],
        "edges": [{"source": edge.source, "target": edge.target} for edge in dag.template.edges],
        "input_node": dag.template.input_node,
        "output_node": dag.template.output_node,
    }


def canonical_hashes(dag: Any, *, collapse_identity: bool) -> dict[str, str]:
    by_node = {node.id: node for node in dag.nodes}
    hashes: dict[str, str] = {}

    def resolve(node_id: str) -> str:
        if node_id in hashes:
            return hashes[node_id]
        if node_id == dag.template.input_node:
            hashes[node_id] = INPUT_FINGERPRINT
            return hashes[node_id]
        parent_hashes = [resolve(parent) for parent in dag.template.predecessors(node_id)]
        node = by_node[node_id]
        merge = node.merge
        if merge in COMMUTATIVE_MERGES:
            parent_hashes = sorted(parent_hashes)
        if collapse_identity and node.op_name in STRICT_EQUIVALENT_OPS and (len(parent_hashes) == 1):
            hashes[node_id] = parent_hashes[0]
            return hashes[node_id]
        payload = {"op": node.op_name, "params": _jsonable(dict(node.params)), "merge": merge, "parents": parent_hashes}
        hashes[node_id] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return hashes[node_id]

    for node_id in dag.template.topological_order():
        resolve(node_id)
    return hashes


def _ancestor_closure(dag: Any, node_id: str) -> set[str]:
    seen: set[str] = set()

    def visit(current: str) -> None:
        if current in seen:
            return
        if current != dag.template.input_node:
            seen.add(current)
        for parent in dag.template.predecessors(current):
            visit(parent)

    visit(node_id)
    return seen


def _predict_seconds(
    cost: Any, calibration: CalibrationResult | None, suffix_key: str | None = None, prefix_key: str | None = None
) -> float:
    if calibration is None:
        return float(cost.compute_flops)
    if calibration.kappas and (suffix_key or prefix_key):
        return max(0.0, float(calibration.predict_with_kappa(cost, suffix_key, prefix_key)))
    return max(0.0, float(calibration.predict(cost)))


def _predict_incremental_seconds(cost: Any, calibration: CalibrationResult | None) -> float:
    if calibration is not None:
        return max(
            0.0,
            float(
                calibration.alpha_compute * cost.compute_flops
                + calibration.beta_memory * cost.memory_bytes
                + calibration.gamma_comm * cost.comm_volume
            ),
        )
    return float(cost.compute_flops)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _hash_json(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _allocate(total: int, buckets: int) -> list[int]:
    buckets = max(1, buckets)
    base = total // buckets
    remainder = total % buckets
    return [base + (1 if index < remainder else 0) for index in range(buckets)]
