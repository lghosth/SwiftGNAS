from __future__ import annotations
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ParamDef:
    source: str
    default: Any
    values: tuple[Any, ...] = ()
    value_type: str | None = None

    @property
    def searchable(self) -> bool:
        return self.source == "searchable"


@dataclass(frozen=True, slots=True)
class OpDef:
    name: str
    tags: tuple[str, ...]
    builtin: bool
    supported_domains: tuple[str, ...]
    io_signature: dict[str, Any]
    params: dict[str, ParamDef]
    description: str = ""
    factory_key: str | None = None
    cost_kind: str | None = None
    cost_formula: Mapping[str, str] | None = None

    def searchable_params(self) -> dict[str, ParamDef]:
        return {name: param for name, param in self.params.items() if param.searchable}

    def supports_domain(self, domain: str) -> bool:
        return domain in self.supported_domains


@dataclass(slots=True)
class RegistryData:
    operators: list[OpDef]
    io_types: dict[str, str]
    schema_version: int = 2
    mode: str = "dag"
    path: Path | None = None
    _by_domain_name: dict[tuple[str, str], OpDef] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        by_domain_name: dict[tuple[str, str], OpDef] = {}
        for op in self.operators:
            for domain in op.supported_domains:
                key = (domain, op.name)
                if key in by_domain_name:
                    raise ValueError(f"duplicate registry operator for domain/name: {key}")
                by_domain_name[key] = op
        self._by_domain_name = by_domain_name

    def get_by_name(self, name: str | OpDef, *, domain: str = "gnn") -> OpDef:
        if isinstance(name, OpDef):
            return name
        return self.get_by_domain_name(domain, name)

    def get_by_domain_name(self, domain: str, name: str) -> OpDef:
        try:
            return self._by_domain_name[domain, name]
        except KeyError as exc:
            raise ValueError(f"operator registry does not contain op: {name} for domain: {domain}") from exc

    def get_by_tags(self, tags: Iterable[str] | str) -> list[OpDef]:
        expected = {tags} if isinstance(tags, str) else set(tags)
        if not expected:
            return list(self.operators)
        return [op for op in self.operators if expected.issubset(set(op.tags))]

    def get_by_domain(self, domain: str) -> list[OpDef]:
        return [op for op in self.operators if op.supports_domain(domain)]
