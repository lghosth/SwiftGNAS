from __future__ import annotations
import dataclasses
from pathlib import Path
import yaml
from swiftgnas.runtime.pipeline.config import PipelineConfig, resolve_dataset_recipe
from swiftgnas.policy.strategy_presets import apply_strategy_preset

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(__file__).with_name("_configs")
if not CONFIG_DIR.is_dir():
    CONFIG_DIR = ROOT / "configs"


def load_config(path, *, dataset=None, device=None, workers=None, dataset_root=None, output=None):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a mapping")
    raw = dict(raw)
    name = dataset or raw.pop("dataset", "cora")
    raw.pop("dataset", None)
    preset = raw.pop("strategy_preset", "runtime_budget_prototype_v1")
    strategy = raw.pop("strategy_overrides", {})
    fidelity = raw.pop("fidelity_budget", None)
    recipe = raw.get("dataset_recipe")
    for key in raw:
        if key.startswith("fi_") or key in {"qstar_bank_path", "qstar_bank_merge_path", "full_train_rl_baseline"}:
            raise ValueError(f"Research-only option is not distributed: {key}")
    base = PipelineConfig.for_dataset(name, CONFIG_DIR / "datasets.yaml")
    values = resolve_dataset_recipe(name, recipe, path=CONFIG_DIR / "dataset_recipes.yaml") if recipe else {}
    values.update(raw)
    if device is not None:
        values["device"] = device
    if workers is not None:
        values["gpu_count"] = workers
    if dataset_root is not None:
        values["dataset_root"] = Path(dataset_root).resolve()
    if output is not None:
        values["output_dir"] = Path(output).resolve()
    values.setdefault("dag_template", CONFIG_DIR / "search_space.json")
    values["dag_template"] = Path(values["dag_template"])
    if not values["dag_template"].is_absolute():
        relative = values["dag_template"]
        if relative.parts and relative.parts[0] == "configs":
            relative = Path(*relative.parts[1:])
        values["dag_template"] = CONFIG_DIR / relative
    for key in ["dataset_root", "output_dir"]:
        if key in values and values[key] is not None:
            values[key] = Path(values[key]).resolve()
    if isinstance(values.get("fan_out"), list):
        values["fan_out"] = tuple(values["fan_out"])
    fields = {f.name for f in dataclasses.fields(PipelineConfig)}
    unknown = set(values) - fields
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    return apply_strategy_preset(base, preset, yaml_overrides=strategy, fidelity_budget=fidelity, base_overrides=values)
