from __future__ import annotations
import time
import torch
from baselines.native.core.timing_profile import call as native_call

COST_FIELDS = ("feature_storage", "snapshot_delivery", "cache_index_reuse")


def validate_cost_options(config, device=None):
    storage = config.get("feature_storage", "cpu_gather_v1")
    delivery = config.get("snapshot_delivery", "full_v1")
    reuse = config.get("cache_index_reuse", False)
    if storage not in ("cpu_gather_v1", "gpu_resident_v1"):
        raise ValueError("unknown PG feature_storage")
    if delivery not in ("full_v1", "conditional_v1"):
        raise ValueError("unknown PG snapshot_delivery")
    if type(reuse) is not bool:
        raise ValueError("PG cache_index_reuse must be bool")
    if storage == "gpu_resident_v1" and torch.device(device or config.get("device", "cpu")).type != "cuda":
        raise ValueError("gpu_resident_v1 requires a CUDA worker; no CPU fallback")
    return {key: config[key] for key in COST_FIELDS if key in config}


def tensor_identity(value):
    return (id(value), value._version, tuple(value.shape), tuple(value.stride()), value.dtype, value.device)


class StaticInputs:
    def __init__(self, x, y, device):
        validate_cost_options({"feature_storage": "gpu_resident_v1"}, device)
        if x.device.type != "cpu" or y.device.type != "cpu" or x.size(0) != y.size(0):
            raise ValueError("static PG inputs require matching CPU node rows")
        self.cpu_x, self.cpu_y = (x, y)
        self.device = torch.device(device)
        self.identity = (tensor_identity(x), tensor_identity(y), self.device)
        self.released = False
        self.reuse_count = 0
        self.uuid = None
        begin = time.perf_counter()
        self.x, self.y = self._copy_static()
        self.setup_seconds = time.perf_counter() - begin
        self.release_seconds = None
        self.input_bytes = x.numel() * x.element_size() + y.numel() * y.element_size()
        self.description = {
            "x": {"shape": list(x.shape), "dtype": str(x.dtype), "element_size_bytes": x.element_size()},
            "y": {"shape": list(y.shape), "dtype": str(y.dtype), "element_size_bytes": y.element_size()},
        }
        if self.x.device.type == "cuda":
            self.uuid = str(getattr(torch.cuda.get_device_properties(self.x.device), "uuid", "not_exposed"))

    def _copy_static(self):
        x = self.cpu_x.to(self.device, copy=True)
        y = self.cpu_y.to(self.device, copy=True)
        if x.device.type != "cuda" or y.device != x.device:
            raise RuntimeError("PG static copy did not reach requested CUDA device")
        torch.cuda.synchronize(x.device)
        return (x, y)

    def check_identity(self, x, y, device):
        if self.released:
            raise RuntimeError("PG static inputs released")
        if (tensor_identity(x), tensor_identity(y), torch.device(device)) != self.identity:
            raise ValueError("PG static input dataset/device identity changed; recreate worker")

    def gather(self, ids, seed_count=None):
        if self.released:
            raise RuntimeError("PG static inputs released")
        device_ids = native_call("DATA", "input_id_h2d", ids.to, self.x.device)
        x = native_call("DATA", "resident_feature_gather", self.x.__getitem__, device_ids)
        y = (
            None
            if seed_count is None
            else native_call("DATA", "resident_label_gather", self.y.__getitem__, device_ids[:seed_count])
        )
        return (x, y)

    def receipt(self):
        return {
            "requested": "gpu_resident_v1",
            "effective": "gpu_resident_v1",
            "resident_scope": "full_input_features_per_worker",
            "device": self._released_device if self.released else str(self.x.device),
            "device_uuid": self.uuid,
            "inputs": self.description,
            "resident_bytes": 0 if self.released else self.input_bytes,
            "initial_copy_bytes": self.input_bytes,
            "setup_seconds": self.setup_seconds,
            "candidate_uses": self.reuse_count,
            "candidate_reuse_count": max(0, self.reuse_count - 1),
            "released": self.released,
            "release_seconds": self.release_seconds,
            "release_semantics": "live_tensor_refs; allocator_reserved_not_forced",
        }

    def release(self):
        if not self.released:
            begin = time.perf_counter()
            if self.x.device.type == "cuda":
                torch.cuda.synchronize(self.x.device)
            effective_device = str(self.x.device)
            self.x, self.y = (torch.empty(0), torch.empty(0))
            self.released = True
            self.release_seconds = time.perf_counter() - begin
            self._released_device = effective_device
        result = self.receipt()
        result["device"] = self._released_device
        return result
