from __future__ import annotations
from swiftgnas.ir.dag import DagSpec

CONTEXT_DIM = 7


def build_node_contexts(template: DagSpec) -> dict[str, tuple[float, ...]]:
    successors = {node.id: 0 for node in template.nodes}
    for edge in template.edges:
        successors[edge.source] = successors.get(edge.source, 0) + 1
    topo_order = template.topological_order()
    topo_index = {node_id: index for index, node_id in enumerate(topo_order)}
    denom = max(len(topo_order) - 1, 1)
    contexts: dict[str, tuple[float, ...]] = {}
    for node in template.nodes:
        in_degree = len(template.predecessors(node.id))
        out_degree = successors.get(node.id, 0)
        fusion_candidates = node.fusion_search_spaces or ("sum",)
        op_candidate_count = float(len(node.op_search_space))
        node_type = node.fixed_attrs.get("node_type")
        if not node.op_search_space and isinstance(node_type, str) and (node_type not in {"", "input", "unresolved"}):
            op_candidate_count = 1.0
        has_fusion_choice = 1.0 if in_degree > 1 else 0.0
        fusion_candidate_count = float(len(fusion_candidates)) if in_degree > 1 else 0.0
        contexts[node.id] = (
            float(topo_index[node.id]) / float(denom),
            float(in_degree),
            float(out_degree),
            1.0 if node.id == template.output_node else 0.0,
            op_candidate_count,
            has_fusion_choice,
            fusion_candidate_count,
        )
    return contexts
