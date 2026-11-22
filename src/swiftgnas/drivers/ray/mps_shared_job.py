from __future__ import annotations
import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path


def run_shared_job(payload_path, request_sha, output, parent, timeout, ownership, payload):
    import torch
    from swiftgnas.drivers.ray.mps_final_protocol import choose_champion, group_eval_seconds, verify_candidate
    from swiftgnas.execution.trainers.eval_timing import combine_eval_timing_observations
    from swiftgnas.execution.trainers.mps_processes import ProcessSupervisor, alive, check_clients

    if torch.cuda.is_initialized() or payload["max_active"] != 2:
        raise ValueError("joint guardian requires CPU isolation and fixed two-client capacity")
    end = time.monotonic() + timeout
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    visible = env.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise ValueError("joint guardian requires one assigned device")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--id=" + visible, "--query-gpu=uuid", "--format=csv,noheader,nounits"], text=True, timeout=10
    ).strip()
    if not gpu.startswith("GPU-") or "\n" in gpu:
        raise ValueError("invalid assigned UUID")
    env["CUDA_VISIBLE_DEVICES"] = gpu

    def guard(supervisor=None):
        if time.monotonic() >= end or not alive(parent) or (output.parent / "cancelled").exists():
            raise RuntimeError("joint parent died or deadline/cancellation reached")
        listing = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True, timeout=10
        )
        allowed = supervisor.allowed_gpu_pids() if supervisor is not None else set()
        for line in listing.splitlines():
            device, pid = (v.strip() for v in line.split(","))
            if device == gpu and int(pid) not in allowed:
                raise RuntimeError("foreign GPU process on shared F device")

    guard()
    root = Path(tempfile.mkdtemp(prefix="uj-"))
    root.rmdir()
    ownership["private_root"] = str(root)
    stop, owner_out = (output.parent / "inputs-stop", output.parent / "inputs-owner.json")
    rows, groups, observations, shared = ([], [], [], [])
    retained = None
    with ExitStack() as streams:
        with ProcessSupervisor(root, env, cleanup_seconds=60) as supervisor:
            ownership["supervisor"] = supervisor
            (output.parent / "resource-start").touch()
            supervisor.start_mps(
                stdout=streams.enter_context((output.parent / "mps.log").open("x")), guard=lambda: guard(supervisor)
            )
            auth_key = root / "a"
            auth_key.write_bytes(os.urandom(32))
            auth_key.chmod(384)
            base = [
                sys.executable,
                "-m",
                "swiftgnas.drivers.ray.mps_shared_process",
                "--auth-key",
                str(auth_key),
                "--payload",
                str(payload_path),
                "--sha",
                request_sha,
                "--socket",
                str(root / "i"),
                "--stop",
                str(stop),
                "--timeout",
                str(max(0.1, end - time.monotonic()) + 60),
            ]
            owner = supervisor.spawn(
                [*base, "--role", "owner", "--out", str(owner_out)],
                mps=True,
                release_last=True,
                stdout=streams.enter_context((output.parent / "inputs-owner.log").open("x")),
            )
            while not owner_out.with_suffix(".ready.json").exists():
                guard(supervisor)
                check_clients([owner], ready=True)
                time.sleep(0.05)
            chunks = [list(range(i, min(i + 2, len(payload["tasks"])))) for i in range(0, len(payload["tasks"]), 2)]
            for offset in range(0, len(chunks), 2):
                clients, paths = ([], [])
                members = chunks[offset : offset + 2]
                started = time.monotonic()
                for index, indices in enumerate(members, offset):
                    path = output.parent / f"joint-client-{index}.pt"
                    paths.append(path)
                    clients.append(
                        supervisor.spawn(
                            [*base, "--role", "client", "--out", str(path), "--indices", ",".join(map(str, indices))],
                            mps=True,
                            stdout=streams.enter_context((output.parent / f"joint-client-{index}.log").open("x")),
                        )
                    )
                completion = {}
                while True:
                    guard(supervisor)
                    check_clients([owner], ready=True)
                    done = check_clients(clients)
                    for index, client in enumerate(clients):
                        if client.poll() is not None and index not in completion:
                            completion[index] = time.monotonic() - started
                    if done:
                        break
                    time.sleep(0.05)
                reports = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
                batch = []
                for indices, report in zip(members, reports, strict=True):
                    expected = {payload["tasks"][i].proposal_id: payload["tasks"][i] for i in indices}
                    if len(report["rows"]) != len(expected) or {r["proposal_id"] for r in report["rows"]} != set(
                        expected
                    ):
                        raise ValueError("joint client vector incomplete/duplicated")
                    for row in report["rows"]:
                        if row["input_sha256"] != request_sha:
                            raise ValueError("joint input binding mismatch")
                        if payload.get("endpoint") is None:
                            verify_candidate(
                                row,
                                expected[row["proposal_id"]],
                                payload["final_seed"],
                                payload["config"],
                                payload["execution_determinism_mode"],
                            )
                    batch.extend(report["rows"])
                    if report["shared_inputs"]["gpu_uuid"] != gpu:
                        raise ValueError("shared input consumer device mismatch")
                    shared.append(report["shared_inputs"])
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
                evaluations = [r["eval_seconds"] for r in reports]
                clocks = [completion[i] for i in range(len(clients))]
                groups.append(
                    {
                        "proposal_ids": [r["proposal_id"] for r in batch],
                        "client_members": [[payload["tasks"][i].proposal_id for i in indices] for indices in members],
                        "completion_seconds": clocks,
                        "client_eval_seconds": evaluations,
                        "critical_path_eval_seconds": group_eval_seconds(clocks, evaluations),
                    }
                )
                observations.extend((r["eval_timing"] for r in reports))
            if not supervisor.discover_servers():
                raise RuntimeError("joint processes never connected to private MPS")
            stop.touch()
            while not check_clients([owner]):
                guard(supervisor)
                time.sleep(0.05)
            import json

            receipt = json.loads(owner_out.read_text())
            consumers = {r["consumer_pid"] for r in shared}
            if (
                not receipt["closed"]
                or receipt.get("remaining_allocated") != 0
                or set(receipt["consumers"]) != consumers
            ):
                raise RuntimeError("shared input release/consumer coverage unconfirmed")
            if any(
                (r["asset_id"] != receipt["asset_id"] or r["owner"] != receipt["descriptor"]["owner"] for r in shared)
            ):
                raise ValueError("clients did not use the same original shared input asset")
    result = {
        "input_sha256": request_sha,
        "rows": rows,
        "champion": retained,
        "groups": groups,
        "eval_seconds": None
        if any((g["critical_path_eval_seconds"] is None for g in groups))
        else sum((g["critical_path_eval_seconds"] for g in groups)),
        "eval_timing": combine_eval_timing_observations(observations),
        "timing_source": "mps_n1_process_group_completion_v1",
        "shared_inputs": {
            "owner": receipt,
            "clients": shared,
            "client_limit": 2,
            "models_per_client": 2,
            "candidate_limit": 4,
        },
    }
    torch.save(result, output)


def main():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import argparse
    import torch
    from swiftgnas.drivers.ray.mps_final_job import run_job
    from swiftgnas.drivers.ray.mps_final_protocol import load_request
    from swiftgnas.execution.trainers.mps_processes import ProcessIdentity

    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=int, nargs=3, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    args = parser.parse_args()
    load_request(args.payload, args.sha)
    if torch.cuda.is_initialized():
        raise RuntimeError("joint guardian initialized CUDA during bootstrap")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
    run_job(args.payload, args.sha, args.out, ProcessIdentity(*args.parent), args.timeout)


if __name__ == "__main__":
    main()
