from __future__ import annotations
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


@contextmanager
def _request_directory():
    root = Path(tempfile.mkdtemp(prefix="un1-final-"))
    try:
        yield root
    except BaseException as exc:
        exc.add_note(f"MPS request diagnostics retained at {root}")
        raise
    else:
        shutil.rmtree(root)


class MPSFinalWorkerCore:
    def __init__(self, worker_id: int, dataset: Any, registry: Any, config_snapshot: dict[str, Any]):
        import ray
        import torch

        if torch.cuda.is_initialized():
            raise RuntimeError("MPS final actor must not initialize CUDA")
        if isinstance(dataset, ray.ObjectRef):
            dataset = ray.get(dataset)
        if getattr(dataset.x, "is_cuda", False):
            raise ValueError("MPS final requires CPU dataset transport")
        self.worker_id = worker_id
        self.dataset = dataset
        self.config = dict(config_snapshot)
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._retained: dict[str, Any] | None = None
        self._retained_candidates: dict[str, dict[str, Any]] | None = None
        self._retained_candidates_final_seed: int | None = None
        self._retained_candidates_config: dict[str, Any] | None = None
        self._retained_candidates_tasks: dict[str, Any] = {}
        self._retained_final_permissions: dict[str, dict[str, Any]] | None = None
        self._retained_final_consumed: set[str] = set()
        self._details: dict[str, Any] | None = None
        self._cleanup_confirmed = True
        self._cleanup_receipt = None

    def _refresh_cleanup(self):
        if self._cleanup_receipt is not None:
            path, digest = self._cleanup_receipt
            if path.exists():
                receipt = json.loads(path.read_text())
                self._cleanup_confirmed = (
                    receipt.get("input_sha256") == digest and receipt.get("cleanup_confirmed") is True
                )

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        import torch
        from ray import cloudpickle
        from swiftgnas.execution.trainers.mps_processes import identity

        if self._cancel.is_set():
            raise RuntimeError("MPS final actor is closing")
        if not self._cleanup_confirmed:
            raise RuntimeError("previous MPS request cleanup is unconfirmed")
        if torch.cuda.is_initialized():
            raise RuntimeError("MPS final actor acquired a CUDA context")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible or "," in visible:
            raise RuntimeError("MPS final actor requires exactly one Ray-assigned visible GPU")
        parent = identity(os.getpid())
        if parent is None:
            raise RuntimeError("MPS actor identity unavailable")
        timeout = float(self.config.get("final_mps_timeout_seconds", 3600))
        with _request_directory() as directory:
            root = Path(directory)
            source, output = (root / "payload.pkl", root / "result.pt")
            source.write_bytes(cloudpickle.dumps(payload))
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            cmd = [
                sys.executable,
                "-m",
                "swiftgnas.drivers.ray.mps_shared_job"
                if self.config.get("final_intra_gpu_mode") == "mps_small_group_v1"
                else "swiftgnas.drivers.ray.mps_final_job",
                "--payload",
                str(source),
                "--sha",
                digest,
                "--out",
                str(output),
                "--parent",
                str(parent.pid),
                str(parent.start),
                str(parent.session),
                "--timeout",
                str(timeout),
            ]
            with (root / "guardian.log").open("w+") as log:
                process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                self._cleanup_confirmed = False
                self._cleanup_receipt = (root / "cleanup.json", digest)
                try:
                    end = time.monotonic() + timeout
                    while process.poll() is None:
                        if self._cancel.is_set() or time.monotonic() >= end:
                            raise RuntimeError("MPS actor request cancelled/expired")
                        time.sleep(0.05)
                    if process.returncode != 0 or not output.exists():
                        log.seek(0)
                        raise RuntimeError(f"MPS guardian failed: {log.read()[-6000:]}")
                    result = torch.load(output, map_location="cpu", weights_only=True)
                    if result.get("input_sha256") != digest or self._cancel.is_set():
                        raise ValueError("MPS guardian input identity mismatch/cancelled")
                    self._refresh_cleanup()
                    if not self._cleanup_confirmed:
                        raise RuntimeError("MPS guardian ended without confirmed cleanup")
                    return result
                finally:
                    if process.poll() is None:
                        (root / "cancelled").touch()
                        if (root / "guardian-ready").exists():
                            process.terminate()
                        try:
                            process.wait(timeout=75)
                        except subprocess.TimeoutExpired as exc:
                            raise RuntimeError(
                                f"MPS guardian cleanup did not finish; inspect PID {process.pid}"
                            ) from exc
                    if not (root / "cleanup.json").exists() and (not (root / "resource-start").exists()):
                        (root / "cleanup.json").write_text(
                            json.dumps(
                                {
                                    "input_sha256": digest,
                                    "cleanup_confirmed": True,
                                    "basis": "guardian_exited_before_resource_start",
                                }
                            )
                        )
                    self._refresh_cleanup()

    def _payload(self, tasks, final_seed, config):
        if not config.get("validation_only_seal") or config.get("evaluation_roles") != "val_only":
            raise ValueError("mps_v1 requires sealed val-only F training")
        if not tasks or len({task.proposal_id for task in tasks}) != len(tasks):
            raise ValueError("MPS final requires nonempty distinct tasks")
        return {
            "dataset": self.dataset,
            "tasks": list(tasks),
            "final_seed": final_seed,
            "config": {
                **config,
                "worker_id": self.worker_id,
                **(
                    {"final_intra_gpu_mode": "mps_small_group_v1"}
                    if self.config.get("final_intra_gpu_mode") == "mps_small_group_v1"
                    else {}
                ),
            },
            "execution_determinism_mode": self.config["execution_determinism_mode"],
            "max_active": self.config.get("final_mps_max_active", 3),
        }

    def train_final_independent_batch(self, tasks, *, final_seed: int, config: dict[str, Any]):
        from swiftgnas.drivers.ray.mps_final_protocol import normalize_retained_final_candidates, verify_candidate
        from swiftgnas.runtime.method.paper_runtime import (
            FinalNumericalFailureV1,
            TimedWorkerBatchV1,
            ValidationOnlyFinalResultV1,
        )

        with self._lock:
            self._idle.clear()
            self._retained = None
            self._retained_candidates = None
            self._retained_candidates_tasks = {}
            self._retained_final_permissions = None
            self._retained_final_consumed = set()
            self._details = None
            try:
                retention = normalize_retained_final_candidates(config)
                started = time.perf_counter()
                payload = self._payload(tasks, final_seed, config)
                output = self._request(payload)
                rows = output["rows"]
                if self.config.get("final_intra_gpu_mode") == "mps_small_group_v1":
                    from swiftgnas.drivers.ray.mps_shared_inputs import asset_identity

                    shared = output.get("shared_inputs", {})
                    holder = shared.get("owner", {})
                    descriptor = holder.get("descriptor", {})
                    clients = shared.get("clients", [])
                    if (
                        (shared.get("client_limit"), shared.get("models_per_client"), shared.get("candidate_limit"))
                        != (2, 2, 4)
                        or not holder.get("closed")
                        or holder.get("remaining_allocated") != 0
                        or (descriptor.get("input_sha256") != output["input_sha256"])
                        or (holder.get("asset_id") != asset_identity(descriptor))
                        or (not clients)
                        or ({c.get("consumer_pid") for c in clients} != set(holder.get("consumers", [])))
                        or any(
                            (
                                c.get("asset_id") != holder["asset_id"]
                                or c.get("owner") != descriptor.get("owner")
                                or c.get("gpu_uuid") != descriptor.get("gpu_uuid")
                                for c in clients
                            )
                        )
                    ):
                        raise ValueError("joint F shared input binding/release/limits mismatch")
                expected = {t.proposal_id: t for t in tasks}
                if len(rows) != len(expected) or {r["proposal_id"] for r in rows} != set(expected):
                    raise ValueError("MPS final result vector incomplete")
                from swiftgnas.drivers.ray.mps_final_protocol import training_spec_digest
                from swiftgnas.execution.numerical_failure import (
                    normalize_failure_detail,
                    normalize_numerical_failure_protocol,
                )
                from swiftgnas.runtime.method.paper_runtime import effective_final_seed_v1, final_checkpoint_identity_v1

                effective_config = payload["config"]
                converted = []
                successes = []
                retained_map: dict[str, dict[str, Any]] = {}
                for row in rows:
                    task = expected[row["proposal_id"]]
                    if row.get("input_sha256") != output["input_sha256"]:
                        raise ValueError("MPS candidate payload identity mismatch")
                    if row.get("terminal_status") == "numerical_failure":
                        verify_candidate(row, task, final_seed, effective_config, payload["execution_determinism_mode"])
                        converted.append(
                            FinalNumericalFailureV1(
                                task.proposal_id,
                                self.worker_id,
                                normalize_failure_detail(row["numerical_failure"]),
                                run_telemetry=row.get("run_telemetry"),
                            )
                        )
                    else:
                        if row.get("terminal_status", "trained") != "trained":
                            raise ValueError("unknown MPS candidate terminal status")
                        seed = effective_final_seed_v1(final_seed, task.proposal_id)
                        checkpoint = final_checkpoint_identity_v1(
                            protocol="validation_only_fresh_v1", proposal_id=task.proposal_id, effective_seed=seed
                        )
                        if (
                            row.get("effective_seed") != seed
                            or row.get("checkpoint_identity") != checkpoint
                            or row.get("training_spec_sha256")
                            != training_spec_digest(
                                task, final_seed, effective_config, payload["execution_determinism_mode"]
                            )
                        ):
                            raise ValueError("MPS candidate training identity mismatch")
                        if "test_accuracy" in row:
                            raise ValueError("sealed MPS candidate leaked test accuracy")
                        import math

                        val = row.get("validation_accuracy")
                        digest = row.get("state_sha256")
                        if (
                            isinstance(val, bool)
                            or not isinstance(val, (float, int))
                            or (not math.isfinite(val))
                            or (not 0 <= val <= 1)
                        ):
                            raise ValueError("invalid MPS candidate validation accuracy")
                        if (
                            not isinstance(digest, str)
                            or len(digest) != 64
                            or any((c not in "0123456789abcdef" for c in digest))
                        ):
                            raise ValueError("invalid MPS candidate checkpoint digest")
                        successes.append(row)
                        if retention is not None:
                            if len(successes) > retention[1]:
                                raise ValueError("retained final candidates exceed the bounded limit")
                            checkpoint_path = row.get("checkpoint_path")
                            checkpoint_file_sha256 = row.get("checkpoint_file_sha256")
                            if (
                                not isinstance(checkpoint_path, str)
                                or not Path(checkpoint_path).is_absolute()
                                or (not Path(checkpoint_path).is_file())
                            ):
                                raise ValueError("MPS retained final candidate checkpoint artifact is missing")
                            if (
                                not isinstance(checkpoint_file_sha256, str)
                                or len(checkpoint_file_sha256) != 64
                                or any((c not in "0123456789abcdef" for c in checkpoint_file_sha256))
                            ):
                                raise ValueError("invalid MPS retained final candidate file digest")
                            if hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest() != checkpoint_file_sha256:
                                raise ValueError("MPS retained final candidate checkpoint file digest mismatch")
                            retained_map[row["proposal_id"]] = {
                                "proposal_id": row["proposal_id"],
                                "effective_seed": seed,
                                "checkpoint_identity": checkpoint,
                                "state_sha256": digest,
                                "training_spec_sha256": row["training_spec_sha256"],
                                "validation_accuracy": float(row["validation_accuracy"]),
                                "checkpoint_path": checkpoint_path,
                                "checkpoint_file_sha256": checkpoint_file_sha256,
                            }
                        converted.append(
                            ValidationOnlyFinalResultV1(
                                task.proposal_id,
                                self.worker_id,
                                row["validation_accuracy"],
                                row["checkpoint_identity"],
                                run_telemetry=row.get("run_telemetry"),
                            )
                        )
                champion = output["champion"]
                if successes:
                    from swiftgnas.drivers.ray.mps_final_protocol import choose_champion

                    expected_champion = choose_champion(successes)
                    if (
                        champion is None
                        or champion.get("proposal_id") != expected_champion["proposal_id"]
                        or champion.get("validation_accuracy") != expected_champion["validation_accuracy"]
                        or (champion.get("input_sha256") != output["input_sha256"])
                    ):
                        raise ValueError("MPS champion training payload or ranking mismatch")
                    verify_candidate(
                        champion,
                        expected[champion["proposal_id"]],
                        final_seed,
                        effective_config,
                        payload["execution_determinism_mode"],
                    )
                    if config.get("retain_champion_model"):
                        self._retained = {
                            "report": champion,
                            "task": expected[champion["proposal_id"]],
                            "final_seed": final_seed,
                            "config": dict(effective_config),
                        }
                elif (
                    champion is not None
                    or normalize_numerical_failure_protocol(config.get("numerical_failure_protocol")) is None
                ):
                    raise ValueError("MPS all-failed vector requires explicit protocol and no champion")
                if retention is not None:
                    self._retained_candidates = retained_map
                    self._retained_candidates_final_seed = final_seed
                    self._retained_candidates_config = dict(effective_config)
                    self._retained_candidates_tasks = dict(expected)
                self._details = {
                    "groups": output["groups"],
                    "source": output["timing_source"],
                    "max_active": payload["max_active"],
                    **(
                        {"shared_inputs": output["shared_inputs"], "candidate_limit": 4, "models_per_client": 2}
                        if self.config.get("final_intra_gpu_mode") == "mps_small_group_v1"
                        else {}
                    ),
                    "input_sha256": output["input_sha256"],
                    "checkpoint_receipts": {
                        r["proposal_id"]: {
                            "terminal_status": "numerical_failure",
                            "numerical_failure": r["numerical_failure"],
                        }
                        if r.get("terminal_status") == "numerical_failure"
                        else {
                            key: r[key]
                            for key in ("effective_seed", "checkpoint_identity", "state_sha256", "training_spec_sha256")
                        }
                        for r in rows
                    },
                }
                return TimedWorkerBatchV1(
                    phase="final",
                    worker_id=self.worker_id,
                    rows=tuple(converted),
                    wall_seconds=time.perf_counter() - started,
                    eval_seconds=output["eval_seconds"],
                    eval_timing=output["eval_timing"],
                )
            except BaseException:
                self._retained = None
                self._retained_candidates = None
                self._retained_candidates_tasks = {}
                self._retained_final_permissions = None
                self._details = None
                raise
            finally:
                self._idle.set()

    def seal_retained_final_candidates(self, selections):
        with self._lock:
            if self._retained_final_permissions is not None:
                raise ValueError("retained final candidate manifest is already sealed")
            candidates = self._retained_candidates
            if candidates is None:
                raise ValueError("no retained original F candidates are available to seal")
            if not candidates and selections:
                raise ValueError("retained final selection is not an original F candidate of this worker")
            allowlist: dict[str, dict[str, Any]] = {}
            metadata: list[dict[str, Any]] = []
            previous_rank = 0
            for selection in selections:
                row = dict(selection)
                proposal_id = row.get("proposal_id")
                if not isinstance(proposal_id, str) or not proposal_id:
                    raise ValueError("retained final selection requires a proposal_id")
                if row.get("worker_id") != self.worker_id:
                    raise ValueError("retained final selection has a wrong worker owner")
                if proposal_id in allowlist:
                    raise ValueError("retained final selection repeats a proposal_id")
                if proposal_id in self._retained_final_consumed:
                    raise ValueError("retained final selection was already evaluated")
                entry = candidates.get(proposal_id)
                if entry is None:
                    raise ValueError("retained final selection is not an original F candidate of this worker")
                if row.get("checkpoint_identity") != entry["checkpoint_identity"]:
                    raise ValueError("retained final selection checkpoint identity mismatch")
                rank = row.get("rank")
                if isinstance(rank, bool) or not isinstance(rank, int) or rank <= previous_rank:
                    raise ValueError("retained final selection ranks must be positive and strictly increasing")
                previous_rank = rank
                selection_val_accuracy = row.get("selection_val_accuracy")
                if (
                    isinstance(selection_val_accuracy, bool)
                    or not isinstance(selection_val_accuracy, (int, float))
                    or (not 0 <= selection_val_accuracy <= 1)
                    or (float(selection_val_accuracy) != entry["validation_accuracy"])
                ):
                    raise ValueError("retained final selection validation accuracy differs from the original F report")
                allowlist[proposal_id] = {
                    **entry,
                    "rank": rank,
                    "selection_val_accuracy": float(selection_val_accuracy),
                }
                metadata.append(
                    {
                        **entry,
                        "worker_id": self.worker_id,
                        "rank": rank,
                        "selection_val_accuracy": float(selection_val_accuracy),
                    }
                )
            self._retained_final_permissions = allowlist
            return metadata

    def evaluate_retained_final_candidate(self, proposal_id, checkpoint_identity, eval_device=None):
        from swiftgnas.drivers.ray.mps_final_protocol import load_retained_final_checkpoint

        with self._lock:
            self._idle.clear()
            try:
                permissions = self._retained_final_permissions
                if permissions is None:
                    raise ValueError("retained final candidate evaluation requires a sealed manifest")
                entry = permissions.get(proposal_id)
                if entry is None:
                    raise ValueError("retained final candidate is not in the sealed manifest")
                if entry["checkpoint_identity"] != checkpoint_identity:
                    raise ValueError("retained final candidate checkpoint identity mismatch")
                del permissions[proposal_id]
                self._retained_final_consumed.add(proposal_id)
                if self._retained_candidates_config is None or self._retained_candidates_final_seed is None:
                    raise ValueError("retained final candidate training config is unavailable")
                task = self._retained_candidates_tasks.get(proposal_id)
                if task is None:
                    raise ValueError("retained final candidate task is unavailable")
                state = load_retained_final_checkpoint(
                    entry["checkpoint_path"],
                    entry["state_sha256"],
                    expected_file_sha256=entry["checkpoint_file_sha256"],
                )
                endpoint = {
                    key: entry[key]
                    for key in (
                        "proposal_id",
                        "effective_seed",
                        "checkpoint_identity",
                        "state_sha256",
                        "training_spec_sha256",
                        "validation_accuracy",
                    )
                }
                endpoint["state"] = state
                config = dict(
                    self._retained_candidates_config, eval_device=eval_device, champion_endpoint_roles="val_and_test"
                )
                payload = self._payload([task], self._retained_candidates_final_seed, config)
                payload["endpoint"] = endpoint
                output = self._request(payload)
                row = output["rows"][0]
                if row["state_sha256"] != entry["state_sha256"]:
                    raise ValueError("MPS retained candidate endpoint restored a different checkpoint")
                if row.get("checkpoint_identity") != checkpoint_identity:
                    raise ValueError("MPS retained candidate endpoint identity mismatch")
                if row.get("endpoint_roles") != "val_and_test":
                    raise ValueError("MPS retained candidate endpoint roles mismatch")
                test = row.get("test_accuracy")
                if isinstance(test, bool) or not isinstance(test, (int, float)):
                    raise ValueError("MPS retained candidate endpoint returned no test accuracy")
                return {
                    **row,
                    "worker_id": self.worker_id,
                    "effective_seed": entry["effective_seed"],
                    "checkpoint_path": entry["checkpoint_path"],
                    "checkpoint_file_sha256": entry["checkpoint_file_sha256"],
                    "rank": entry["rank"],
                    "selection_val_accuracy": entry["selection_val_accuracy"],
                }
            finally:
                self._idle.set()

    def evaluate_retained_final_champion(
        self, proposal_id, checkpoint_identity, eval_device=None, endpoint_roles="val_and_test"
    ):
        if self._retained_candidates is not None:
            raise ValueError(
                "Top-K retained candidates require the sealed candidate endpoint, not the legacy champion endpoint"
            )
        if endpoint_roles not in ("val_and_test", "val_only"):
            raise ValueError(f"unknown champion endpoint roles {endpoint_roles!r}")
        with self._lock:
            self._idle.clear()
            try:
                retained = self._retained
                if retained is None or (
                    retained["report"]["proposal_id"],
                    retained["report"]["checkpoint_identity"],
                ) != (proposal_id, checkpoint_identity):
                    raise ValueError("retained MPS champion identity mismatch")
                config = dict(retained["config"], eval_device=eval_device, champion_endpoint_roles=endpoint_roles)
                payload = self._payload([retained["task"]], retained["final_seed"], config)
                payload["endpoint"] = retained["report"]
                output = self._request(payload)
                row = output["rows"][0]
                if row["state_sha256"] != retained["report"]["state_sha256"]:
                    raise ValueError("MPS endpoint restored a different checkpoint")
                if row["validation_accuracy"] != retained["report"]["validation_accuracy"]:
                    raise ValueError("MPS same-state champion validation changed")
                if row.get("endpoint_roles") != endpoint_roles:
                    raise ValueError("MPS champion endpoint roles mismatch")
                if endpoint_roles == "val_only" and "test_accuracy" in row:
                    raise ValueError("val-only MPS champion endpoint leaked test accuracy")
                return row
            finally:
                self._retained = None
                self._idle.set()

    def clear_retained_final_champion(self):
        with self._lock:
            self._retained = None
            self._retained_candidates = None
            self._retained_candidates_tasks = {}
            self._retained_candidates_config = None
            self._retained_candidates_final_seed = None
            self._retained_final_permissions = None

    def final_execution_details(self):
        return self._details

    def close(self):
        self._cancel.set()
        if not self._idle.wait(timeout=90):
            raise RuntimeError("MPS actor cleanup timed out")
        self._refresh_cleanup()
        if not self._cleanup_confirmed:
            raise RuntimeError(f"MPS resources not confirmed released; retained diagnostics: {self._cleanup_receipt}")
        self.clear_retained_final_champion()
