from __future__ import annotations
from collections.abc import Mapping
from pathlib import Path
from typing import Any
import yaml
from swiftgnas.ir.registry.schema import OpDef, ParamDef, RegistryData

DEFAULT_REGISTRY_PATH = Path(__file__).with_name("operator_registry.yaml")
ALLOWED_PARAM_SOURCES = {"searchable", "fixed"}


def load_registry(path: str | Path | None = None) -> RegistryData:
    registry_path = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
    if not registry_path.exists():
        raise FileNotFoundError(f"operator registry does not exist: {registry_path}")
    with registry_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"operator registry root must be a mapping, got {type(raw).__name__}")
    schema_version = _validate_schema_version(raw.get("schema_version"))
    mode = _validate_mode(raw.get("mode"))
    io_types = _validate_io_types(raw.get("io_types"))
    operators = _validate_operators(raw.get("operators"), io_types)
    return RegistryData(
        operators=operators, io_types=io_types, schema_version=schema_version, mode=mode, path=registry_path
    )


def _validate_schema_version(value: Any) -> int:
    if value in {2, "2"}:
        return 2
    raise ValueError(f"unsupported registry schema_version: {value!r}; only 2 is supported")


def _validate_mode(value: Any) -> str:
    if value == "dag":
        return "dag"
    raise ValueError(f"registry mode must be 'dag', got {value!r}")


def _validate_io_types(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError("registry io_types must be a non-empty mapping")
    io_types: dict[str, str] = {}
    for name, description in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"invalid io_type name: {name!r}")
        if not isinstance(description, str) or not description:
            raise ValueError(f"io_type {name} description must be a non-empty string")
        io_types[name] = description
    return io_types


def _validate_operators(value: Any, io_types: Mapping[str, str]) -> list[OpDef]:
    if not isinstance(value, list) or not value:
        raise ValueError("registry operators must be a non-empty list")
    seen_keys: set[tuple[str, str]] = set()
    operators: list[OpDef] = []
    for index, raw_op in enumerate(value):
        if not isinstance(raw_op, Mapping):
            raise ValueError(f"operators[{index}] must be a mapping")
        name = raw_op.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"operators[{index}].name must be a non-empty string")
        tags = _validate_string_list(raw_op.get("tags") or [], f"operator {name} tags")
        supported_domains = _validate_string_list(raw_op.get("supported_domains"), f"operator {name} supported_domains")
        if len(supported_domains) != 1:
            raise ValueError(f"operator {name} supported_domains must contain exactly one domain")
        for domain in supported_domains:
            key = (domain, name)
            if key in seen_keys:
                raise ValueError(f"duplicate registry operator for domain/name: {key}")
            seen_keys.add(key)
        builtin = raw_op.get("builtin", True)
        if not isinstance(builtin, bool):
            raise ValueError(f"operator {name} builtin must be a bool")
        description = raw_op.get("description", "")
        if description is None:
            description = ""
        if not isinstance(description, str):
            raise ValueError(f"operator {name} description must be a string")
        factory_key = raw_op.get("factory_key")
        if factory_key is not None and (not isinstance(factory_key, str) or not factory_key):
            raise ValueError(f"operator {name} factory_key must be a non-empty string")
        cost_kind = raw_op.get("cost_kind")
        if cost_kind is not None and (not isinstance(cost_kind, str) or not cost_kind):
            raise ValueError(f"operator {name} cost_kind must be a non-empty string")
        if cost_kind is not None:
            from swiftgnas.ir.cost.formulas import COST_KINDS

            if cost_kind not in COST_KINDS:
                raise ValueError(f"operator {name} cost_kind={cost_kind!r} not in {sorted(COST_KINDS)}")
        cost_formula = raw_op.get("cost_formula")
        if cost_kind == "custom" and cost_formula is None:
            raise ValueError(f"operator {name} has cost_kind=custom but no cost_formula")
        if cost_formula is not None:
            if not isinstance(cost_formula, Mapping):
                raise ValueError(f"operator {name} cost_formula must be a mapping")
            for key, value in cost_formula.items():
                if key not in ("compute", "memory", "comm"):
                    raise ValueError(f"operator {name} cost_formula has unknown key: {key!r}")
                if not isinstance(value, str) or not value:
                    raise ValueError(f"operator {name} cost_formula.{key} must be a non-empty string")
            if cost_kind != "custom":
                raise ValueError(f"operator {name} has cost_formula but cost_kind={cost_kind!r} (must be 'custom')")
            from swiftgnas.ir.cost.formulas import _safe_eval, _validate_and_compile

            dummy_ns = {
                "n_nodes": 1000,
                "n_edges": 5000,
                "e_with_loops": 6000,
                "input_dim": 64,
                "output_dim": 128,
                "bytes_per_element": 4,
            }
            raw_params = raw_op.get("params", {})
            if isinstance(raw_params, Mapping) and "num_heads" in raw_params:
                test_ns = {**dummy_ns, "heads": 4, "head_out": 32}
            else:
                test_ns = dict(dummy_ns)
            for key, formula_str in cost_formula.items():
                try:
                    _validate_and_compile(formula_str)
                    result = _safe_eval(formula_str, test_ns)
                    if result < 0:
                        raise ValueError(f"result {result} is negative")
                except ValueError as exc:
                    raise ValueError(f"operator {name} cost_formula.{key} is invalid: {exc}") from exc
        io_signature = _validate_io_signature(name, raw_op.get("io_signature"), io_types)
        params = _validate_params(name, raw_op.get("params", {}))
        operators.append(
            OpDef(
                name=name,
                tags=tags,
                builtin=builtin,
                supported_domains=supported_domains,
                description=description,
                factory_key=factory_key,
                cost_kind=cost_kind,
                cost_formula=cost_formula,
                io_signature=io_signature,
                params=params,
            )
        )
    return operators


def _validate_io_signature(op_name: str, value: Any, io_types: Mapping[str, str]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"operator {op_name} is missing a valid io_signature")
    inputs = _validate_signature_mapping(op_name, "inputs", value.get("inputs", {}), io_types)
    runtime_inputs = _validate_signature_mapping(op_name, "runtime_inputs", value.get("runtime_inputs", {}), io_types)
    output = value.get("output")
    if not isinstance(output, str) or output not in io_types:
        raise ValueError(f"operator {op_name} io_signature.output references unknown io_type: {output!r}")
    return {"inputs": inputs, "runtime_inputs": runtime_inputs, "output": output}


def _validate_signature_mapping(
    op_name: str, field_name: str, value: Any, io_types: Mapping[str, str]
) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"operator {op_name} io_signature.{field_name} must be a mapping")
    normalized: dict[str, str] = {}
    for arg_name, io_type in value.items():
        if not isinstance(arg_name, str) or not arg_name:
            raise ValueError(f"operator {op_name} io_signature.{field_name} has invalid arg name: {arg_name!r}")
        if not isinstance(io_type, str) or io_type not in io_types:
            raise ValueError(
                f"operator {op_name} io_signature.{field_name}.{arg_name} references unknown io_type: {io_type!r}"
            )
        normalized[arg_name] = io_type
    return normalized


def _validate_params(op_name: str, value: Any) -> dict[str, ParamDef]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"operator {op_name} params must be a mapping")
    params: dict[str, ParamDef] = {}
    for param_name, raw_param in value.items():
        if not isinstance(param_name, str) or not param_name:
            raise ValueError(f"operator {op_name} has invalid param name: {param_name!r}")
        if not isinstance(raw_param, Mapping):
            raise ValueError(f"operator {op_name}.{param_name} definition must be a mapping")
        source = raw_param.get("source")
        if source not in ALLOWED_PARAM_SOURCES:
            raise ValueError(f"operator {op_name}.{param_name} source must be one of {sorted(ALLOWED_PARAM_SOURCES)}")
        if "default" not in raw_param:
            raise ValueError(f"operator {op_name}.{param_name} is missing default")
        default = raw_param["default"]
        values = raw_param.get("values", ())
        if source == "searchable":
            if not isinstance(values, list) or not values:
                raise ValueError(f"operator {op_name}.{param_name} searchable values must be a non-empty list")
            if default not in values:
                raise ValueError(f"operator {op_name}.{param_name} default={default!r} is not in values")
            normalized_values = tuple(values)
        else:
            if values not in ((), None, []):
                raise ValueError(f"operator {op_name}.{param_name} is fixed and must not declare values")
            normalized_values = ()
        value_type = raw_param.get("type")
        if value_type is not None and (not isinstance(value_type, str)):
            raise ValueError(f"operator {op_name}.{param_name} type must be a string")
        params[param_name] = ParamDef(source=source, default=default, values=normalized_values, value_type=value_type)
    return params


def _validate_string_list(value: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field_name} must be a non-empty list of strings")
    if any((not isinstance(item, str) or not item for item in value)):
        raise ValueError(f"{field_name} must be a non-empty list of non-empty strings")
    return tuple(value)
