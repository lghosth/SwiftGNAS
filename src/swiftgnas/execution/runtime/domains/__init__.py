from swiftgnas.execution.runtime.domains.base import RuntimeDomain
from swiftgnas.execution.runtime.domains.cnn import CNNRuntimeDomain
from swiftgnas.execution.runtime.domains.dnn import DNNRuntimeDomain
from swiftgnas.execution.runtime.domains.gnn import GNNRuntimeDomain

_KNOWN_DOMAINS: dict[str, type[RuntimeDomain]] = {
    "cnn": CNNRuntimeDomain,
    "dnn": DNNRuntimeDomain,
    "gnn": GNNRuntimeDomain,
}
_INSTANCES: dict[str, RuntimeDomain] = {}
_REGISTERED: set[str] = set()


def _normalize_runtime_domain(domain: str | None) -> str:
    if not isinstance(domain, str) or not domain:
        raise ValueError(f"runtime domain must be a non-empty string, got {domain!r}")
    return domain


def get_runtime_domain(domain: str | None) -> RuntimeDomain:
    domain = _normalize_runtime_domain(domain)
    try:
        domain_cls = _KNOWN_DOMAINS[domain]
    except KeyError as exc:
        raise KeyError(f"unknown runtime domain: {domain}") from exc
    if domain not in _INSTANCES:
        _INSTANCES[domain] = domain_cls()
    return _INSTANCES[domain]


def ensure_domain_registered(domain: str | None) -> None:
    domain = _normalize_runtime_domain(domain)
    if domain in _REGISTERED:
        return
    get_runtime_domain(domain).register_factories()
    _REGISTERED.add(domain)


__all__ = [
    "CNNRuntimeDomain",
    "DNNRuntimeDomain",
    "GNNRuntimeDomain",
    "RuntimeDomain",
    "ensure_domain_registered",
    "get_runtime_domain",
]
