from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from swiftgnas.ir.dag import DagSpec, parse_frontend_dag_json


def load_dag_template(path: str | Path, *, config: Any = None) -> DagSpec:
    with Path(path).open("r", encoding="utf-8") as handle:
        template = parse_frontend_dag_json(json.load(handle))
    if config is not None:
        from swiftgnas.ir.dag.regularization import apply_fixed_dropout
        from swiftgnas.policy.regularization import configured_recipe

        template = apply_fixed_dropout(template, configured_recipe(config))
    return template
