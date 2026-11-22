from __future__ import annotations
import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from swiftgnas.execution.trainers.mps_processes import ProcessIdentity, ProcessSupervisor, alive, check_clients


def run_job(payload_path: Path, request_sha: str, output: Path, parent: ProcessIdentity, timeout: float) -> None:
    ownership = {"supervisor": None, "private_root": None}
    try:

        def cancel(*_args):
            raise RuntimeError("MPS job cancelled")

        signal.signal(signal.SIGTERM, cancel)
        signal.signal(signal.SIGINT, cancel)
        (output.parent / "guardian-ready").touch()
        if (output.parent / "cancelled").exists():
            raise RuntimeError("MPS job cancelled before initialization")
        _run_job(payload_path, request_sha, output, parent, timeout, ownership)
    except BaseException as exc:
        (output.parent / "failure.json").write_text(json.dumps({"error": repr(exc)}))
        raise
    finally:
        supervisor = ownership["supervisor"]
        receipt = {
            "input_sha256": request_sha,
            "cleanup_confirmed": supervisor is None or supervisor.closed,
            "private_root": ownership["private_root"],
        }
        path = output.parent / "cleanup.json"
        temporary = path.with_suffix(".partial")
        temporary.write_text(json.dumps(receipt))
        os.replace(temporary, path)


def _run_job(payload_path, request_sha, output, parent, timeout, ownership):
    import torch
    from swiftgnas.drivers.ray.mps_final_protocol import (
        choose_champion,
        group_eval_seconds,
        load_request,
        normalize_retained_final_candidates,
        store_retained_final_checkpoint,
        verify_candidate,
    )
    from swiftgnas.execution.trainers.eval_timing import combine_eval_timing_observations

    payload = load_request(payload_path, request_sha)
    if torch.cuda.is_initialized():
        raise RuntimeError("MPS guardian must remain CPU-only")
    retention = normalize_retained_final_candidates(payload["config"])
    if retention is not None and payload["config"].get("final_intra_gpu_mode") != "mps_v1":
        raise ValueError("original F retention requires final_intra_gpu_mode=mps_v1")
    if payload["config"].get("final_intra_gpu_mode") == "mps_small_group_v1":
        from swiftgnas.drivers.ray.mps_shared_job import run_shared_job

        return run_shared_job(payload_path, request_sha, output, parent, timeout, ownership, payload)
    deadline = time.monotonic() + timeout

    def guard():
        if time.monotonic() >= deadline or not alive(parent) or (output.parent / "cancelled").exists():
            raise RuntimeError("MPS parent died or training deadline expired")

    guard()
    q = payload["max_active"]
    if type(q) is not int or not 1 <= q <= 3:
        raise ValueError("MPS active group bound must be 1..3")
    groups, rows, observations = ([], [], [])
    retained = None
    retained_candidates = 0
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    visible = env.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise RuntimeError("MPS job requires one visible GPU")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--id=" + visible, "--query-gpu=uuid", "--format=csv,noheader,nounits"], text=True, timeout=10
    ).strip()
    if not gpu.startswith("GPU-") or "\n" in gpu:
        raise RuntimeError("assigned GPU did not resolve to a unique UUID")
    env["CUDA_VISIBLE_DEVICES"] = gpu

    def check_gpu(supervisor=None):
        listing = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True, timeout=10
        )
        allowed = supervisor.allowed_gpu_pids() if supervisor is not None else set()
        for row in listing.splitlines():
            device, pid = (v.strip() for v in row.split(","))
            if device == gpu and int(pid) not in allowed:
                raise RuntimeError(f"foreign GPU process {pid} on MPS final device")

    check_gpu()
    root = Path(tempfile.mkdtemp(prefix="un1-"))
    root.rmdir()
    ownership["private_root"] = str(root)
    try:
        with ExitStack() as streams:
            with ProcessSupervisor(root, env, cleanup_seconds=60) as supervisor:
                ownership["supervisor"] = supervisor
                (output.parent / "resource-start").touch()
                guard()
                supervisor.start_mps(stdout=streams.enter_context((output.parent / "mps.log").open("x")), guard=guard)
                for offset in range(0, len(payload["tasks"]), q):
                    indices = list(range(offset, min(offset + q, len(payload["tasks"]))))
                    clients = []
                    start = time.monotonic()
                    for index in indices:
                        path = output.parent / f"client-{index}.pt"
                        cmd = [
                            sys.executable,
                            "-m",
                            "swiftgnas.drivers.ray.mps_final_client",
                            "--payload",
                            str(payload_path),
                            "--sha",
                            request_sha,
                            "--index",
                            str(index),
                            "--out",
                            str(path),
                        ]
                        clients.append(
                            supervisor.spawn(
                                cmd,
                                mps=True,
                                stdout=streams.enter_context((output.parent / f"client-{index}.log").open("x")),
                            )
                        )
                    completion = {}
                    next_check = 0.0
                    saw_server = False
                    while True:
                        guard()
                        done = check_clients(clients)
                        for index, client in zip(indices, clients, strict=True):
                            if client.poll() is not None and index not in completion:
                                completion[index] = time.monotonic() - start
                        if time.monotonic() >= next_check or done:
                            check_gpu(supervisor)
                            saw_server = saw_server or bool(supervisor.servers)
                            next_check = time.monotonic() + 0.5
                        if done:
                            if not saw_server:
                                raise RuntimeError("MPS clients never connected to a verified private server")
                            break
                        time.sleep(0.05)
                    batch = []
                    for index in indices:
                        report = torch.load(output.parent / f"client-{index}.pt", map_location="cpu", weights_only=True)
                        if report["input_sha256"] != request_sha:
                            raise ValueError("MPS client input binding mismatch")
                        if payload.get("endpoint") is None:
                            verify_candidate(
                                report,
                                payload["tasks"][index],
                                payload["final_seed"],
                                payload["config"],
                                payload["execution_determinism_mode"],
                            )
                            if retention is not None and report.get("terminal_status", "trained") == "trained":
                                retained_candidates += 1
                                if retained_candidates > retention[1]:
                                    raise ValueError("original F retention exceeds the bounded candidate limit")
                                report.update(
                                    store_retained_final_checkpoint(
                                        retention[0], payload["config"]["worker_id"], report
                                    )
                                )
                        batch.append(report)
                    if payload.get("endpoint") is not None:
                        rows.extend(batch)
                    else:
                        eligible = [
                            r
                            for r in batch + ([] if retained is None else [retained])
                            if r.get("terminal_status", "trained") == "trained"
                        ]
                        if eligible:
                            retained = dict(choose_champion(eligible))
                        rows.extend(({k: v for k, v in r.items() if k != "state"} for r in batch))
                    evals = [r["eval_seconds"] for r in batch]
                    timings = [completion[index] for index in indices]
                    groups.append(
                        {
                            "proposal_ids": [payload["tasks"][i].proposal_id for i in indices],
                            "completion_seconds": timings,
                            "client_eval_seconds": evals,
                            "critical_path_eval_seconds": group_eval_seconds(timings, evals),
                        }
                    )
                    observations.extend((r.get("eval_timing") for r in batch))
                    guard()
        eval_total = (
            None
            if any((g["critical_path_eval_seconds"] is None for g in groups))
            else sum((g["critical_path_eval_seconds"] for g in groups))
        )
        result = {
            "input_sha256": request_sha,
            "rows": rows,
            "champion": retained,
            "eval_seconds": eval_total,
            "eval_timing": combine_eval_timing_observations(observations),
            "groups": groups,
            "timing_source": "mps_group_completion_minus_non_eval_max_v1",
        }
        guard()
        torch.save(result, output)
    except BaseException as exc:
        (output.parent / "failure.json").write_text(json.dumps({"error": repr(exc)}))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=int, nargs=3, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    args = parser.parse_args()
    run_job(args.payload, args.sha, args.out, ProcessIdentity(*args.parent), args.timeout)
