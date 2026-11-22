from __future__ import annotations
import random
from itertools import count
from swiftgnas.controllers.base import Proposal
from swiftgnas.controllers.param_search import sample_params_for_node
from swiftgnas.ir.dag import DagSpec, ResolvedDag, ResolvedDagNode
from swiftgnas.ir.dag.regularization import resolve_fixed_node, validate_template_registry
from swiftgnas.ir.dag.resolver import DAGNodeResolver
from swiftgnas.ir.dag.validator import validate_dag_topology
from swiftgnas.ir.identity import new_proposal_id, structure_fingerprint
from swiftgnas.ir.registry import RegistryData


class RandomDAGController:
    def __init__(
        self,
        template: DagSpec,
        registry: RegistryData,
        *,
        seed: int | None = None,
        resolver: DAGNodeResolver | None = None,
        max_resample_attempts: int = 32,
    ) -> None:
        validate_template_registry(template, registry)
        self.template = template
        self.registry = registry
        self.resolver = resolver or DAGNodeResolver(registry)
        self.max_resample_attempts = max_resample_attempts
        self._rng = random.Random(seed)
        self._proposal_ids = count(1)
        self.total_proposed = 0
        self.total_observed = 0
        self.best_score = None
        errors = validate_dag_topology(template, registry, domain=template.domain)
        if errors:
            detail = "\n".join((f"- {error.message}" for error in errors))
            raise ValueError(f"unresolved DAG topology validation failed:\n{detail}")

    def propose(self, count: int = 1, bank_plan: list[int] | None = None) -> list[Proposal]:
        proposals: list[Proposal] = []
        for _ in range(count):
            resolved = self._sample_valid_dag()
            proposal_id = new_proposal_id("dag-random", next(self._proposal_ids))
            proposals.append(
                Proposal(
                    dag=resolved,
                    proposal_id=proposal_id,
                    fingerprint=structure_fingerprint(resolved),
                    metadata={"controller": "dag-random"},
                )
            )
        self.total_proposed += len(proposals)
        return proposals

    def observe(self, results: list[object]) -> None:
        self.total_observed += len(results)
        for result in results:
            metrics = getattr(result, "metrics", result if isinstance(result, dict) else {})
            if not isinstance(metrics, dict):
                continue
            score = metrics.get("test_accuracy", metrics.get("accuracy"))
            if score is None:
                continue
            self.best_score = score if self.best_score is None else max(self.best_score, score)

    def forget(self, proposal_ids: list[str]) -> None:
        return None

    def _sample_valid_dag(self) -> ResolvedDag:
        last_errors = None
        for _ in range(self.max_resample_attempts):
            resolved_nodes = tuple(
                (self._resolve_node(node) for node in self.template.nodes if node.id != self.template.input_node)
            )
            resolved = ResolvedDag(template=self.template, nodes=resolved_nodes)
            last_errors = validate_dag_topology(
                self._resolved_validation_spec(resolved), self.registry, domain=self.template.domain
            )
            if not last_errors:
                return resolved
        detail = "\n".join((f"- {error.message}" for error in last_errors or []))
        raise ValueError(f"RandomDAGController could not sample a valid DAG:\n{detail}")

    def _resolve_node(self, node) -> ResolvedDagNode:
        fixed = resolve_fixed_node(self.template, node, self.resolver)
        if fixed is not None:
            return fixed
        op_name = self._choose_op(node)
        op_def = self.registry.get_by_name(op_name, domain=self.template.domain)
        sampled_params = self._sample_params(op_def, node=node)
        merge = self._choose_merge(node)
        return self.resolver.resolve_node(
            node,
            op_name=op_name,
            config=sampled_params,
            merge=merge,
            input_count=len(self.template.predecessors(node.id)),
            domain=self.template.domain,
        )

    def _choose_op(self, node) -> str:
        node_type = node.fixed_attrs.get("node_type")
        if isinstance(node_type, str) and node_type and (node_type not in {"input", "unresolved"}):
            return self.registry.get_by_name(node_type, domain=self.template.domain).name
        if not node.op_search_space:
            raise ValueError(f"node {node.id} is missing op_search_space")
        candidates = [
            self.registry.get_by_name(name, domain=self.template.domain).name for name in node.op_search_space
        ]
        return self._rng.choice(candidates)

    def _sample_params(self, op_def, *, node) -> dict:
        return sample_params_for_node(op_def, node=node, rng=self._rng)

    def _choose_merge(self, node) -> str | None:
        if len(self.template.predecessors(node.id)) <= 1:
            return None
        candidates = list(node.fusion_search_spaces or ("sum",))
        invalid = [candidate for candidate in candidates if candidate not in {"sum", "concat"}]
        if invalid:
            raise ValueError(f"node {node.id} fusion_search_spaces contains unsupported merges: {invalid}")
        return self._rng.choice(candidates)

    def _resolved_validation_spec(self, resolved: ResolvedDag) -> DagSpec:
        resolved_by_id = {node.id: node for node in resolved.nodes}
        nodes = []
        for node in self.template.nodes:
            if node.id == self.template.input_node:
                fixed_attrs = dict(node.fixed_attrs)
                fixed_attrs["node_type"] = "input"
                nodes.append(_replace_node_attrs(node, fixed_attrs))
                continue
            resolved_node = resolved_by_id[node.id]
            fixed_attrs = dict(node.fixed_attrs)
            fixed_attrs["node_type"] = resolved_node.op_name
            nodes.append(_replace_node_attrs(node, fixed_attrs))
        return DagSpec(
            nodes=tuple(nodes),
            edges=self.template.edges,
            input_node=self.template.input_node,
            output_node=self.template.output_node,
            domain=self.template.domain,
            metadata=self.template.metadata,
        )


def _replace_node_attrs(node, fixed_attrs):
    from dataclasses import replace

    return replace(node, fixed_attrs=fixed_attrs)
