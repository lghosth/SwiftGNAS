from __future__ import annotations
import hashlib
import json
import socket
import struct
from dataclasses import replace
from typing import Any

SCHEMA = "cuda_ipc_xy_v1"
MAX_MESSAGE = 1024 * 1024


def _legacy_allocation_receipt(tensors, snapshot, device_index):
    allocations = {}
    for name, tensor in tensors.items():
        pointer = tensor.data_ptr()
        matches = [
            segment
            for segment in snapshot
            if segment["device"] == device_index
            and segment["address"] <= pointer < segment["address"] + segment["total_size"]
        ]
        if len(matches) != 1:
            raise RuntimeError("legacy MPS input allocation cannot be verified before CUDA IPC export")
        segment = matches[0]
        allocations[name] = {
            "address": segment["address"],
            "bytes": segment["total_size"],
            "segment_type": segment["segment_type"],
        }
    if allocations["x"]["address"] == allocations["labels"]["address"] and allocations["x"]["segment_type"] == "large":
        raise RuntimeError("legacy MPS X/labels share a large CUDA allocation; refusing unsafe IPC export")
    return {"policy": "cloned_labels_pre_volta_v1", "allocations": allocations}


def prepare_owner_inputs(payload, device):
    import torch

    target = torch.device(device)
    legacy = target.type == "cuda" and torch.cuda.get_device_properties(target).major < 7
    tensors = {name: getattr(payload["dataset"], name).to(target) for name in ("x", "labels")}
    if not legacy:
        return (tensors, {"policy": "original_v1"})
    tensors["labels"] = tensors["labels"].clone()
    index = target.index if target.index is not None else torch.cuda.current_device()
    receipt = _legacy_allocation_receipt(tensors, torch.cuda.memory_snapshot(), index)
    return (tensors, receipt)


def describe_inputs(payload: dict[str, Any], gpu_uuid: str, owner: dict[str, int]) -> dict[str, Any]:
    ds = payload["dataset"]
    return {
        "schema": SCHEMA,
        "input_sha256": payload["input_sha256"],
        "gpu_uuid": gpu_uuid,
        "owner": owner,
        "tensors": {
            name: {"shape": list(getattr(ds, name).shape), "dtype": str(getattr(ds, name).dtype)}
            for name in ("x", "labels")
        },
    }


def asset_identity(descriptor: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()


def attach_inputs(payload, descriptor, tensors, *, gpu_uuid, device):
    import torch

    owner = descriptor.get("owner", {})
    if set(owner) != {"pid", "start"} or any((type(owner[k]) is not int or owner[k] <= 0 for k in owner)):
        raise ValueError("invalid shared input owner")
    if descriptor != describe_inputs(payload, gpu_uuid, owner) or set(tensors) != {"x", "labels"}:
        raise ValueError("shared input request/UUID/schema binding mismatch")
    target = torch.device(device)
    for name, tensor in tensors.items():
        expected = descriptor["tensors"][name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != target
            or list(tensor.shape) != expected["shape"]
            or (str(tensor.dtype) != expected["dtype"])
            or tensor.requires_grad
        ):
            raise ValueError("shared input device/shape/dtype/gradient mismatch")
    ds = payload["dataset"]
    if any((getattr(ds, f).device.type != "cpu" for f in ("edge_index", "train_mask", "val_mask", "test_mask"))):
        raise ValueError("shared input topology must remain CPU")
    return replace(ds, **tensors)


def send_message(connection: socket.socket, message: Any) -> None:
    from multiprocessing.reduction import ForkingPickler
    import torch.multiprocessing

    blob = bytes(ForkingPickler.dumps(message))
    if len(blob) > MAX_MESSAGE:
        raise ValueError("shared input control message too large")
    connection.sendall(struct.pack("!I", len(blob)) + blob)


def receive_message(connection: socket.socket) -> Any:
    from multiprocessing.reduction import ForkingPickler
    import torch.multiprocessing

    def read(size):
        parts = bytearray()
        while len(parts) < size:
            part = connection.recv(size - len(parts))
            if not part:
                raise RuntimeError("shared input producer disconnected")
            parts.extend(part)
        return bytes(parts)

    size = struct.unpack("!I", read(4))[0]
    if not 0 < size <= MAX_MESSAGE:
        raise ValueError("invalid shared input message size")
    return ForkingPickler.loads(read(size))
