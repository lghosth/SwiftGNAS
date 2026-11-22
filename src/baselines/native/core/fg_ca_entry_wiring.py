from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

WIRING_SCHEMA = "fg_ca_entry_wiring_0927a_v1"
LEGACY_DEFAULT_LR = 0.01
LEGACY_DEFAULT_HIDDEN_DROPOUT = 0.5
FG_WORKER_NUM_CPUS = 4
DRIVER_CPU_MARGIN = 2
TEST_PLACEHOLDER = "all_false_placeholder_v1"
DATASET_NAMES = {
    "coauthor-cs": "Coauthor-CS",
    "flickr": "Flickr",
    "reddit": "Reddit",
    "ogbn-arxiv": "ogbn-arxiv",
    "ogbn-products": "ogbn-products",
}
RECEIPT_REQUIRED = frozenset({"coauthor-cs"})
REFERENCE_CACHE_DIRS = {
    "flickr": "Flickr",
    "reddit": "Reddit",
    "ogbn-arxiv": "ogbn_arxiv",
    "ogbn-products": "ogbn_products",
}
_REFERENCE_OFFLINE_CACHE_GROUPS = {
    "flickr": {
        "sub": "Flickr",
        "groups": [
            ("raw/adj_full.npz", "raw/feats.npy", "raw/class_map.json", "raw/role.json", "processed/data.pt"),
            ("raw/adj_full.npz", "raw/feats.npy", "raw/class_map.json", "raw/role.json"),
        ],
        "split": None,
    },
    "reddit": {
        "sub": "Reddit",
        "groups": [
            ("raw/reddit_data.npz", "raw/reddit_graph.npz", "processed/data.pt"),
            ("raw/reddit_data.npz", "raw/reddit_graph.npz"),
        ],
        "split": None,
    },
    "ogbn-arxiv": {
        "sub": "ogbn_arxiv",
        "groups": [
            ("RELEASE_v1.txt", "raw/edge.csv.gz", "raw/node-feat.csv.gz", "processed/geometric_data_processed.pt"),
            (
                "RELEASE_v1.txt",
                "raw/edge.csv.gz",
                "raw/node-feat.csv.gz",
                "raw/node-label.csv.gz",
                "raw/num-node-list.csv.gz",
                "raw/num-edge-list.csv.gz",
                "raw/node_year.csv.gz",
            ),
        ],
        "split": "time",
    },
    "ogbn-products": {
        "sub": "ogbn_products",
        "groups": [
            ("RELEASE_v1.txt", "raw/edge.csv.gz", "raw/node-feat.csv.gz", "processed/geometric_data_processed.pt"),
            (
                "RELEASE_v1.txt",
                "raw/edge.csv.gz",
                "raw/node-feat.csv.gz",
                "raw/node-label.csv.gz",
                "raw/num-node-list.csv.gz",
                "raw/num-edge-list.csv.gz",
            ),
        ],
        "split": "sales_ranking",
    },
}
_REQUIRED_DIGESTS = ("x", "y", "edge_index", "train_mask", "val_mask")


class EntryWiringError(ValueError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EntryWiringError(message)


def normalize_dataset_name(name: str) -> str:
    norm = str(name).strip().lower().replace("_", "-")
    return norm


def reference_dataset_name(name: str) -> Optional[str]:
    return DATASET_NAMES.get(normalize_dataset_name(name))


def available_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return int(os.cpu_count() or 1)


def resolve_cpu_ray_resources(
    num_workers: int,
    *,
    worker_num_cpus: int = FG_WORKER_NUM_CPUS,
    extra_actor_cpus: int = 0,
    driver_margin: int = DRIVER_CPU_MARGIN,
    available_cpus: Optional[int] = None,
) -> Dict[str, Any]:
    _require(
        isinstance(num_workers, int) and (not isinstance(num_workers, bool)) and (num_workers > 0),
        f"num_workers 必须是正整数，得到 {num_workers!r}",
    )
    available = int(available_cpus if available_cpus is not None else available_cpu_count())
    required = int(num_workers) * int(worker_num_cpus) + int(extra_actor_cpus) + int(driver_margin)
    plan = {
        "num_workers": int(num_workers),
        "worker_num_cpus": int(worker_num_cpus),
        "extra_actor_cpus": int(extra_actor_cpus),
        "driver_margin": int(driver_margin),
        "required_cpus": required,
        "available_cpus": available,
        "ray_num_cpus": required,
    }
    _require(
        required <= available,
        f"CPU Ray 资源不足：需要 {required}（{num_workers} worker × {worker_num_cpus} CPU + 额外 actor {extra_actor_cpus} + driver 余量 {driver_margin}），本机可用 {available}；请减少 num_workers，不能以虚报 Ray 资源绕过",
    )
    return plan


def _num(value: Any, key: str) -> float:
    _require(isinstance(value, (int, float)) and (not isinstance(value, bool)), f"{key} 必须是数值，得到 {value!r}")
    return float(value)


def _first(mapping: Mapping[str, Any], keys, prefix: str):
    found = [(k, _num(mapping[k], f"{prefix}.{k}")) for k in keys if mapping.get(k) is not None]
    if not found:
        return (None, None)
    values = {v for _, v in found}
    _require(len(values) == 1, f"{prefix} 内同义字段取值冲突: " + ", ".join((f"{prefix}.{k}={v}" for k, v in found)))
    return (found[0][1], f"{prefix}.{found[0][0]}")


def _validate_effective_lr(value: float, source: str) -> float:
    _require(math.isfinite(value) and value > 0.0, f"生效 lr 必须为有限数且 > 0，得到 {value}（来源 {source}）")
    return value


def _validate_effective_hidden_dropout(value: float, source: str) -> float:
    _require(
        math.isfinite(value) and 0.0 <= value < 1.0,
        f"生效 hidden dropout 必须为有限数且在 [0,1)，得到 {value}（来源 {source}）",
    )
    return value


def resolve_fg_hyperparams(training: Mapping[str, Any], backend: Mapping[str, Any]) -> Dict[str, Any]:
    training = training or {}
    backend = backend or {}
    lr, lr_src = _first(training, ("lr", "learning_rate"), "training")
    if lr is None:
        lr, lr_src = (LEGACY_DEFAULT_LR, "legacy_default")
    dp, dp_src = _first(training, ("hidden_dropout", "dropout"), "training")
    if dp is None:
        dp, dp_src = (LEGACY_DEFAULT_HIDDEN_DROPOUT, "legacy_default")
    _validate_effective_lr(lr, lr_src)
    _validate_effective_hidden_dropout(dp, dp_src)
    conflicts = []
    b_lr, b_lr_src = _first(backend, ("lr", "learning_rate"), "fastgnas_backends")
    if b_lr is not None and b_lr != lr:
        conflicts.append(f"{b_lr_src}={b_lr} 与生效 lr {lr}（来源 {lr_src}）冲突")
    b_dp, b_dp_src = _first(backend, ("hidden_dropout", "dropout"), "fastgnas_backends")
    if b_dp is not None and b_dp != dp:
        conflicts.append(f"{b_dp_src}={b_dp} 与生效 hidden dropout {dp}（来源 {dp_src}）冲突")
    _require(
        not conflicts,
        "FG 超参配置冲突（worker 只消费 training 段；backend 同名字段不生效，须改为一致）: " + "; ".join(conflicts),
    )
    return {
        "lr": {"value": lr, "source": lr_src},
        "hidden_dropout": {"value": dp, "source": dp_src},
        "backend_echo": {
            "learning_rate": {"value": b_lr, "source": b_lr_src},
            "hidden_dropout": {"value": b_dp, "source": b_dp_src},
        },
        "priority": "task config_overrides > merged training config > legacy default (0.01 / 0.5)",
    }


def worker_effective_hparams(task_cfg: Mapping[str, Any], base_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    task_cfg = task_cfg or {}
    base_cfg = base_cfg or {}
    lr, lr_src = _first(task_cfg, ("lr", "learning_rate"), "task")
    if lr is None:
        lr, lr_src = _first(base_cfg, ("lr", "learning_rate"), "training")
    if lr is None:
        lr, lr_src = (LEGACY_DEFAULT_LR, "legacy_default")
    dp, dp_src = _first(task_cfg, ("hidden_dropout", "dropout"), "task")
    if dp is None:
        dp, dp_src = _first(base_cfg, ("hidden_dropout", "dropout"), "training")
    if dp is None:
        dp, dp_src = (LEGACY_DEFAULT_HIDDEN_DROPOUT, "legacy_default")
    _validate_effective_lr(lr, lr_src)
    _validate_effective_hidden_dropout(dp, dp_src)
    return {"lr": lr, "lr_source": lr_src, "hidden_dropout": dp, "hidden_dropout_source": dp_src}


def _tensor_digest(tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_entry_receipt(
    receipt_dir, dataset_arg: str, torch, *, expected_num_classes: Optional[int] = None
) -> Dict[str, Any]:
    receipt_dir = Path(receipt_dir)
    graph_path, receipt_path = (receipt_dir / "graph.pt", receipt_dir / "data_receipt.json")
    _require(graph_path.is_file() and receipt_path.is_file(), f"图 receipt 缺失: {graph_path} / {receipt_path}")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EntryWiringError(f"data_receipt.json 不可解析: {exc}") from exc
    digests = receipt.get("digests")
    _require(isinstance(digests, dict), "data_receipt.json 缺少 digests")
    want = normalize_dataset_name(dataset_arg)
    got = normalize_dataset_name(receipt.get("dataset", ""))
    _require(
        want == got,
        f"receipt 数据集 {receipt.get('dataset')!r} 与入口 --dataset {dataset_arg!r} 不一致（同名/同计数不能替代身份）",
    )
    try:
        graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise EntryWiringError(f"graph.pt 不可读（损坏或截断）: {type(exc).__name__}: {exc}") from exc
    _require(isinstance(graph, dict), "graph.pt 必须是字段字典")
    for key in _REQUIRED_DIGESTS:
        _require(key in graph and key in digests, f"receipt 缺少 {key}（张量或 digest）")
        actual = _tensor_digest(graph[key])
        _require(
            actual == digests[key], f"receipt digest 不匹配: {key}（实收 {actual[:12]}，期望 {str(digests[key])[:12]}）"
        )
    has_test = graph.get("test_mask") is not None
    if has_test or "test_mask" in digests:
        _require(has_test and "test_mask" in digests, "test_mask 张量与 digest 必须同时存在")
        _require(_tensor_digest(graph["test_mask"]) == digests["test_mask"], "receipt digest 不匹配: test_mask")
    x = graph["x"]
    num_nodes = int(x.size(0))
    _require(int(graph.get("num_nodes", num_nodes)) == num_nodes, "num_nodes 与 x 行数不一致")
    _require(int(receipt.get("num_nodes", num_nodes)) == num_nodes, "receipt.num_nodes 与 graph 不一致")
    edge_index = graph["edge_index"]
    _require(edge_index.dim() == 2 and int(edge_index.size(0)) == 2, "edge_index 形状必须为 [2, E]")
    if edge_index.numel():
        _require(
            int(edge_index.min()) >= 0 and int(edge_index.max()) < num_nodes, "edge_index 越界（与节点顺序/数量不符）"
        )
    y = graph["y"]
    _require(y.dim() == 1 and int(y.numel()) == num_nodes, "y 必须是一维且长度等于节点数")
    names = ["train_mask", "val_mask"] + (["test_mask"] if has_test else [])
    for name in names:
        mask = graph[name]
        _require(isinstance(mask, torch.Tensor) and mask.dtype == torch.bool, f"{name} 必须是 bool 张量")
        _require(mask.dim() == 1 and int(mask.numel()) == num_nodes, f"{name} 长度必须等于节点数 {num_nodes}")
    _require(int(graph["train_mask"].sum()) > 0 and int(graph["val_mask"].sum()) > 0, "train/val 划分不能为空")
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            _require(int((graph[a] & graph[b]).sum()) == 0, f"{a} 与 {b} 重叠（划分必须互斥）")
    num_classes = int(y.max().item()) + 1
    if receipt.get("num_classes") is not None:
        _require(int(receipt["num_classes"]) == num_classes, "receipt.num_classes 与 y 不一致")
    if expected_num_classes is not None:
        _require(
            int(expected_num_classes) == num_classes,
            f"配置类别数 {expected_num_classes} 与 receipt 类别数 {num_classes} 不一致",
        )
    out = dict(graph)
    if not has_test:
        out["test_mask"] = torch.zeros(num_nodes, dtype=torch.bool)
    assigned = graph["train_mask"] | graph["val_mask"]
    if has_test:
        assigned = assigned | graph["test_mask"]
    split = {
        "num_nodes": num_nodes,
        "train_nodes": int(graph["train_mask"].sum()),
        "val_nodes": int(graph["val_mask"].sum()),
        "test_nodes": int(graph["test_mask"].sum()) if has_test else None,
        "unassigned_nodes": int(num_nodes - int(assigned.sum())),
        "test_available": has_test,
        "test_source": "receipt" if has_test else TEST_PLACEHOLDER,
        "test_endpoint_allowed": has_test,
    }
    identity = {
        "schema": WIRING_SCHEMA,
        "receipt_dir": str(receipt_dir.resolve()),
        "receipt_schema": receipt.get("schema"),
        "dataset": receipt.get("dataset"),
        "synthetic": bool(receipt.get("synthetic", False)),
        "graph_sha256": receipt.get("graph_sha256"),
        "digests": {k: digests.get(k) for k in (*_REQUIRED_DIGESTS, "test_mask")},
        "num_nodes": num_nodes,
        "num_edges": int(edge_index.size(1)),
        "num_classes": num_classes,
        "feature_dim": int(x.size(1)),
        "feature_policy": (receipt.get("feature_receipt") or {}).get("policy")
        if isinstance(receipt.get("feature_receipt"), dict)
        else None,
        "split": split,
    }
    return {"graph": out, "receipt": receipt, "split": split, "identity": identity}


def peek_entry_receipt(receipt_dir, dataset_arg: str, *, expected_num_classes: Optional[int] = None) -> Dict[str, Any]:
    receipt_dir = Path(receipt_dir)
    graph_path, receipt_path = (receipt_dir / "graph.pt", receipt_dir / "data_receipt.json")
    _require(graph_path.is_file() and receipt_path.is_file(), f"图 receipt 缺失: {graph_path} / {receipt_path}")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EntryWiringError(f"data_receipt.json 不可解析: {exc}") from exc
    _require(isinstance(receipt.get("digests"), dict), "data_receipt.json 缺少 digests")
    want = normalize_dataset_name(dataset_arg)
    got = normalize_dataset_name(receipt.get("dataset", ""))
    _require(
        want == got,
        f"receipt 数据集 {receipt.get('dataset')!r} 与入口 --dataset {dataset_arg!r} 不一致（同名/同计数不能替代身份）",
    )
    num_classes = receipt.get("num_classes")
    if num_classes is not None and expected_num_classes is not None:
        _require(
            int(num_classes) == int(expected_num_classes),
            f"配置类别数 {expected_num_classes} 与 receipt 类别数 {num_classes} 不一致",
        )
    feature_receipt = receipt.get("feature_receipt")
    return {
        "graph_source": "u_graph_receipt_metadata_only",
        "graph_identity_verified": False,
        "verification_note": "dry-run 只解析 receipt 元信息；未读取 graph.pt，图身份未核验。完整核验在真实执行前进行（load_entry_receipt）",
        "receipt_dir": str(receipt_dir.resolve()),
        "receipt_schema": receipt.get("schema"),
        "dataset": receipt.get("dataset"),
        "synthetic": bool(receipt.get("synthetic", False)),
        "graph_sha256": receipt.get("graph_sha256"),
        "num_nodes": receipt.get("num_nodes"),
        "num_classes": num_classes,
        "feature_receipt_policy": feature_receipt.get("policy") if isinstance(feature_receipt, dict) else None,
    }


def install_receipt_loader(partition_module, graph: Mapping[str, Any], data_cls) -> None:
    payload = dict(graph)

    def _receipt_get_dataset(**_kwargs):
        return (None, data_cls(**payload))

    partition_module.get_dataset = _receipt_get_dataset


def _offline_split_missing(base: Path, split: Optional[str]):
    if split is None:
        return []
    sdir = base / "split" / split
    if (sdir / "split_dict.pt").is_file():
        return []
    return [f"split/{split}/{n}" for n in ("train.csv.gz", "valid.csv.gz", "test.csv.gz") if not (sdir / n).is_file()]


def check_reference_loader_offline(dataset_arg: str, dataset_root) -> Dict[str, Any]:
    norm = normalize_dataset_name(dataset_arg)
    _require(
        norm not in RECEIPT_REQUIRED,
        f"{dataset_arg!r} 不被参考 get_dataset 支持；生产入口必须提供 --graph-receipt（U 导出）",
    )
    spec = _REFERENCE_OFFLINE_CACHE_GROUPS.get(norm)
    sub = REFERENCE_CACHE_DIRS.get(norm) if spec is None else spec["sub"]
    _require(
        spec is not None and sub is not None,
        f"{dataset_arg!r} 无参考加载器离线缓存规则；生产入口必须提供 --graph-receipt（U 导出）",
    )
    base = Path(dataset_root) / sub
    if norm.startswith("ogbn-"):
        preferred = Path(dataset_root) / (sub + "_pyg")
        if preferred.exists():
            base = preferred
    _require(base.is_dir(), f"参考加载器本地缓存缺失（{base}）；为避免下载，请提供 --graph-receipt（U 导出）")
    split = spec["split"]
    split_missing = _offline_split_missing(base, split)
    for idx, files in enumerate(spec["groups"]):
        missing = [f for f in files if not (base / f).is_file()]
        if not missing and (not split_missing):
            return {
                "graph_source": "reference_loader_unverified",
                "reference_cache_dir": str(base.resolve()),
                "offline_cache_group": idx,
                "offline_cache_files": list(files),
                "split_dir": f"split/{split}" if split else None,
            }
    best_idx, best_missing = (None, None)
    for idx, files in enumerate(spec["groups"]):
        missing = [f for f in files if not (base / f).is_file()]
        if split_missing:
            missing = missing + split_missing
        if best_missing is None or len(missing) < len(best_missing):
            best_idx, best_missing = (idx, missing)
    raise EntryWiringError(
        f"参考加载器本地缓存不完整（{base}，最接近组 {best_idx}）：缺 {sorted(best_missing)}；为避免下载，请补齐缓存或提供 --graph-receipt（U 导出）"
    )


def training_fields_vs_u_recipe(effective_training: Mapping[str, Any], u_recipe: Optional[Mapping[str, Any]]):
    if not u_recipe:
        return {"u_recipe": None, "differences": {}}
    diffs = {}
    for key in ("batch_size", "fan_out"):
        eff = effective_training.get(key)
        ref = u_recipe.get(key)
        if (
            eff is not None
            and ref is not None
            and (
                list(eff if isinstance(eff, (list, tuple)) else [eff])
                != list(ref if isinstance(ref, (list, tuple)) else [ref])
            )
        ):
            diffs[key] = {"effective": eff, "u_recipe": ref}
    return {"u_recipe": dict(u_recipe), "differences": diffs}
