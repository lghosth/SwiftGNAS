from __future__ import annotations
import copy
from pathlib import Path
import yaml
from swiftgnas.config import ROOT

SYSTEM_KEYS = {"fastgnas": "fastgnas_backends", "ca": "ca_backends", "pipegcn": "pipegcn_backends"}


def load_config(system, path, *, dataset=None, device=None, workers=None, dataset_root=None):
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a mapping")
    config = copy.deepcopy(data)
    key = SYSTEM_KEYS[system]
    backend = config[key]
    if dataset is not None:
        backend["dataset"] = dataset
    if device is not None:
        backend["device"] = device
    if workers is not None:
        backend["num_workers"] = workers
    if backend.get("device") not in {"cpu", "cuda"}:
        raise ValueError("Baseline device must be cpu or cuda")
    if type(backend.get("num_workers")) is not int or backend["num_workers"] < 1:
        raise ValueError("num_workers must be a positive integer")
    config["dataset_root"] = str(Path(dataset_root or config.get("dataset_root", "dataset")).resolve())
    training = config["training"]
    epochs = training.get("epochs", training.get("epochs_per_round"))
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Epochs must be a positive integer")
    search = config.get("nas", config.get("search", backend.get("sampler", {})))
    rounds = search.get("num_search_rounds", search.get("feedback_rounds", 1))
    count = search.get("samples_per_round", search.get("proposals", search.get("total_samples")))
    if type(rounds) is not int or rounds < 1 or type(count) is not int or (count < 1):
        raise ValueError("Search rounds and proposal count must be positive integers")
    return config
