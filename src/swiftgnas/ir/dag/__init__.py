from swiftgnas.ir.dag.context import context_key, extract_op_context
from swiftgnas.ir.dag.ir import (
    ALLOWED_DOMAINS,
    ALLOWED_FUSIONS,
    DagEdgeSpec,
    DagNodeSpec,
    DagSpec,
    ResolvedDag,
    ResolvedDagNode,
)
from swiftgnas.ir.dag.parser import parse_frontend_dag_json
from swiftgnas.ir.dag.resolver import DAGNodeResolver
from swiftgnas.ir.dag.serializer import dag_to_frontend_json, dag_to_internal_dict, internal_dict_to_dag

from_dag_json = parse_frontend_dag_json
to_dag_json = dag_to_frontend_json
__all__ = [
    "ALLOWED_DOMAINS",
    "ALLOWED_FUSIONS",
    "DagEdgeSpec",
    "DagNodeSpec",
    "DagSpec",
    "DAGNodeResolver",
    "ResolvedDag",
    "ResolvedDagNode",
    "context_key",
    "dag_to_frontend_json",
    "dag_to_internal_dict",
    "extract_op_context",
    "from_dag_json",
    "internal_dict_to_dag",
    "parse_frontend_dag_json",
    "to_dag_json",
]
