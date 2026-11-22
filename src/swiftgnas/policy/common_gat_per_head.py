from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from typing import Any
from swiftgnas.ir.dag import ResolvedDag
from swiftgnas.ir.dag.per_head import BANK_SOURCE, META, PROFILE, layer_options, validate_profile
from swiftgnas.ir.dag.regularization import resolve_fixed_node
from swiftgnas.ir.dag.resolver import DAGNodeResolver
from swiftgnas.policy.prefix_policy_bank import (
    FAMILY_MAP_VERSION,
    OPERATOR_FAMILY_MAP,
    Common400BankEntry,
    _bank_payload_digest,
    _prefix_from_dag,
    _profile,
    _resolve_template_hash,
    _structural_prefix_ids,
    _validate_common400_template,
    validate_suffix_capacity,
)


@dataclass(frozen=True)
class PerHeadPrefixBank:
    schema_version: int
    source: str
    bank_id: str
    template_hash: str
    prefix_depth: int
    entries: tuple
    ordered_fingerprints: tuple
    family_by_bank_idx: Any
    canonical_parameter_map: Any
    space_digest: str
    space_structures: tuple
    family_map_version: str = FAMILY_MAP_VERSION

    def __post_init__(self):
        if self.source != BANK_SOURCE or len(self.entries) != 20 or len(self.space_structures) != 400:
            raise ValueError("per-head core requires 20 prefixes and 400 structures")
        if len(set(self.ordered_fingerprints)) != 20:
            raise ValueError("per-head prefix fingerprints must be unique")
        object.__setattr__(self, "family_by_bank_idx", MappingProxyType(dict(self.family_by_bank_idx)))
        object.__setattr__(self, "canonical_parameter_map", MappingProxyType(dict(self.canonical_parameter_map)))

    def as_prefix_bank(self):
        return [entry.as_mapping() for entry in self.entries]


def build_per_head_prefix_bank(
    template,
    registry,
    *,
    graph_stats,
    input_dim,
    strategy="static_khop",
    calibration=None,
    prefix_depth=1,
    template_hash_value=None,
    template_hash_hex=None,
    template_hash=None,
    suffix_validation_attempt_limit=100000,
):
    validate_profile(template)
    if template.metadata.get(META) != PROFILE:
        raise ValueError("per-head bank requires its explicit template profile")
    _validate_common400_template(template)
    if type(prefix_depth) is not int or prefix_depth != 1 or type(input_dim) is not int or (input_dim <= 0):
        raise ValueError("per-head bank requires prefix_depth=1 and positive input_dim")
    if graph_stats is None:
        raise ValueError("graph_stats is required")
    hashes = [x for x in (template_hash_value, template_hash_hex, template_hash) if x is not None]
    if len(hashes) > 1:
        raise ValueError("provide at most one template hash")
    template_identity = _resolve_template_hash(template, hashes[0] if hashes else None)
    resolver = DAGNodeResolver(registry)
    prefix_ids = _structural_prefix_ids(template)
    entries = []
    options = layer_options()
    for op, width, heads, activation in options:
        nodes = []
        for node_id in template.topological_order():
            if node_id == template.input_node:
                continue
            node = template.node_by_id(node_id)
            fixed = resolve_fixed_node(template, node, resolver)
            if fixed is not None:
                nodes.append(fixed)
                continue
            config = {}
            if node_id == "gnn1":
                selected = op
                config = {"hidden_dims": width, **({"num_heads": heads} if op == "gat" else {})}
            elif node_id == "gnn2":
                selected, config = ("gcn", {"hidden_dims": 64})
            else:
                selected = activation if node_id == "act1" else "relu"
            nodes.append(resolver.resolve_node(node, op_name=selected, config=config, domain=template.domain))
        dag = ResolvedDag(template=template, nodes=tuple(nodes))
        cost = _profile(
            dag,
            graph_stats=graph_stats,
            input_dim=input_dim,
            strategy=strategy,
            calibration=calibration,
            registry=registry,
        )
        prefix = _prefix_from_dag(dag, cost, prefix_depth=1, input_dim=input_dim)
        if tuple(prefix.node_ids) != prefix_ids:
            raise ValueError("per-head bank runtime prefix nodes drifted")
        mapping = {n.id: n for n in nodes if n.id in prefix_ids}
        capacity = validate_suffix_capacity(
            template,
            registry,
            prefix_node_ids=prefix_ids,
            prefix_nodes=mapping,
            required_count=20,
            attempt_limit=suffix_validation_attempt_limit,
        )
        entries.append(
            Common400BankEntry(
                1,
                len(entries),
                op,
                OPERATOR_FAMILY_MAP[op],
                activation,
                heads,
                prefix_ids,
                mapping,
                prefix.fingerprint,
                capacity,
            )
        )
    structures = tuple((a + b for a, b in product(options, repeat=2)))
    space_digest = _bank_payload_digest({"profile": PROFILE, "structures": structures})
    fingerprints = tuple((e.runtime_prefix_fingerprint for e in entries))
    identity = {
        "source": BANK_SOURCE,
        "profile": PROFILE,
        "template_hash": template_identity,
        "ordered_fingerprints": fingerprints,
        "space_digest": space_digest,
    }
    return PerHeadPrefixBank(
        1,
        BANK_SOURCE,
        _bank_payload_digest(identity),
        template_identity,
        1,
        tuple(entries),
        fingerprints,
        {e.bank_idx: e.family for e in entries},
        {"gat_width_semantics": "per_head", "concat": True},
        space_digest,
        structures,
    )
