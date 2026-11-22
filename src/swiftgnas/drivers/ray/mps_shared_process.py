from __future__ import annotations
import argparse
import json
import os
import signal
import socket
import struct
import time
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("owner", "client"), required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop", type=Path, required=True)
    parser.add_argument("--indices", default="")
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--auth-key", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    import multiprocessing

    key = args.auth_key.read_bytes()
    if len(key) != 32:
        raise ValueError("invalid run-private IPC key")
    multiprocessing.current_process().authkey = key

    def cancel(*_args):
        raise RuntimeError("shared F process cancelled")

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from swiftgnas.drivers.ray.mps_final_client import execute
    from swiftgnas.drivers.ray.mps_final_protocol import load_request
    from swiftgnas.drivers.ray.mps_joint_client import execute_group
    from swiftgnas.drivers.ray.mps_shared_inputs import (
        asset_identity,
        attach_inputs,
        describe_inputs,
        prepare_owner_inputs,
        receive_message,
        send_message,
    )
    from swiftgnas.execution.trainers.mps_processes import alive, identity, private_process, signal_owned

    payload = load_request(args.payload, args.sha)
    if torch.cuda.is_initialized():
        raise RuntimeError("shared F role initialized CUDA before binding")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
    if args.device.startswith("cuda") and (not visible.startswith("GPU-") or "," in visible):
        raise ValueError("shared F requires exactly one assigned GPU UUID")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    deadline = time.monotonic() + args.timeout
    if args.role == "owner":
        proc = identity(os.getpid())
        if proc is None:
            raise RuntimeError("input owner identity unavailable")
        descriptor = describe_inputs(payload, visible, {"pid": proc.pid, "start": proc.start})
        tensors, allocation = prepare_owner_inputs(payload, args.device)
        if args.device.startswith("cuda"):
            if torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
                raise ValueError("shared F owner device mismatch")
            torch.cuda.synchronize()
        consumers = []
        receipt = {
            "input_allocation": allocation,
            "allocated_bytes": torch.cuda.memory_allocated() if args.device.startswith("cuda") else None,
            "descriptor": descriptor,
            "asset_id": asset_identity(descriptor),
            "consumers": [],
            "logical_bytes": sum((t.numel() * t.element_size() for t in tensors.values())),
        }
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(args.socket))
            args.socket.chmod(384)
            listener.listen(2)
            listener.settimeout(0.2)
            args.out.with_suffix(".ready.json").write_text(json.dumps(receipt))
            try:
                while not args.stop.exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("shared F owner lifetime expired")
                    try:
                        connection, _ = listener.accept()
                    except TimeoutError:
                        continue
                    with connection:
                        connection.settimeout(min(10, max(0.1, deadline - time.monotonic())))
                        pid, uid, _ = struct.unpack(
                            "3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
                        )
                        request = receive_message(connection)
                        if uid != os.getuid() or request != {"input_sha256": args.sha, "gpu_uuid": visible}:
                            raise ValueError("untrusted shared F consumer/request")
                        proc = identity(pid)
                        if proc is None or (
                            args.device.startswith("cuda")
                            and (not private_process(proc, Path(os.environ["CUDA_MPS_PIPE_DIRECTORY"])))
                        ):
                            raise ValueError("unverified shared F consumer identity")
                        consumers.append(proc)
                        send_message(connection, {"descriptor": descriptor, "tensors": tensors})
                        receipt["consumers"].append(pid)
            finally:
                for sig, seconds in ((signal.SIGTERM, 3), (signal.SIGKILL, 2)):
                    for proc in consumers:
                        signal_owned(proc, sig)
                    until = time.monotonic() + seconds
                    while any((alive(p) for p in consumers)) and time.monotonic() < until:
                        time.sleep(0.05)
                if any((alive(p) for p in consumers)):
                    raise RuntimeError("cannot release shared inputs with live consumers")
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                tensors.clear()
                if args.device.startswith("cuda"):
                    torch.cuda.ipc_collect()
                    torch.cuda.empty_cache()
                    receipt["remaining_allocated"] = torch.cuda.memory_allocated()
                receipt["closed"] = True
                args.out.write_text(json.dumps(receipt))
    else:
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(min(30, args.timeout))
            connection.connect(str(args.socket))
            send_message(connection, {"input_sha256": args.sha, "gpu_uuid": visible})
            asset = receive_message(connection)
        dataset = attach_inputs(payload, asset["descriptor"], asset["tensors"], gpu_uuid=visible, device=args.device)
        imported_allocated = torch.cuda.memory_allocated() if args.device.startswith("cuda") else None
        start = time.monotonic()
        try:
            if payload.get("endpoint") is not None:
                row = execute({**payload, "dataset": dataset}, 0, device=args.device)
                result = {"rows": [row], "eval_seconds": row["eval_seconds"], "eval_timing": row["eval_timing"]}
            else:
                indices = [int(value) for value in args.indices.split(",") if value]
                result = execute_group(payload, indices, dataset=dataset, device=args.device)
        finally:
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
        result["shared_inputs"] = {
            "asset_id": asset_identity(asset["descriptor"]),
            "owner": asset["descriptor"]["owner"],
            "gpu_uuid": visible,
            "consumer_pid": os.getpid(),
            "imported_allocated": imported_allocated,
            "fields": {n: str(getattr(dataset, n).device) for n in ("x", "labels", "edge_index")},
        }
        result["client_wall_seconds"] = time.monotonic() - start
        torch.save(result, args.out)


if __name__ == "__main__":
    main()
