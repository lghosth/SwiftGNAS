from __future__ import annotations
from pathlib import Path
from typing import Any
from swiftgnas.runtime.pipeline.config import PipelineConfig
from swiftgnas.runtime.pipeline.record import EvalRecord


def _generate_candidates(config: PipelineConfig, registry: Any, dataset: Any, device: str) -> list[EvalRecord]:
    from swiftgnas.runtime.pipeline.factory import load_dag_template
    from swiftgnas.ir.cost import GraphStats as CGraphStats
    from swiftgnas.ir.cost import dag_cost
    from swiftgnas.ir.dag.context import extract_op_context
    from swiftgnas.search.candidate_generator import GenContext, make_generator

    template = load_dag_template(config.dag_template, config=config)
    graph_stats = CGraphStats(
        num_nodes=dataset.num_nodes, num_edges=dataset.edge_index.size(1), bytes_per_element=config.bytes_per_element
    )
    input_dim = int(dataset.input_shape[-1])
    gen_ctx = GenContext(
        template=template,
        registry=registry,
        graph_stats=graph_stats,
        input_dim=input_dim,
        prefix_depth=config.prefix_depth,
        pool_size=config.pool_size,
        group_size=config.group_size,
        seed=config.seed,
        strategy="static_khop",
        calibration=config.calibration,
    )
    generator = make_generator(
        config, template=template, registry=registry, graph_stats=graph_stats, input_dim=input_dim
    )
    candidates = generator.generate(gen_ctx)
    records: list[EvalRecord] = []
    for i, c in enumerate(candidates):
        ctx = extract_op_context(c)
        dag_dict = {
            "nodes": [{"id": n.id, "op_name": n.op_name, "params": n.params} for n in c.proposal.dag.nodes],
            "edges": [{"source": e.source, "target": e.target} for e in c.proposal.dag.template.edges],
            "input_node": c.proposal.dag.template.input_node,
        }
        cost = dag_cost(
            dag_dict, input_dim=input_dim, graph_stats=graph_stats, strategy="static_khop", registry=registry
        )
        records.append(
            EvalRecord(
                idx=i,
                candidate=c,
                context=tuple(ctx),
                flops=float(cost.total.compute_flops),
                prefix_node_ids=tuple(c.prefix.node_ids),
            )
        )
    return records
