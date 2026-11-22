from __future__ import annotations
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from swiftgnas.app.experiments.artifacts import atomic_write_json
from swiftgnas.execution.eval_streaming import bind_streaming_inference
from swiftgnas.execution.trainers.eval_timing import validate_eval_timing_observation

FINAL_TOPK_TEST_ENDPOINT_SCHEMA = "FinalTopKTestEndpointV1"
FINAL_TOPK_SELECTION_SOURCE = "F_validation"
FINAL_TOPK_SELECTION_CONTRACT = "validation_desc_proposal_id_v1"
RETAINED_FINAL_SHORTLIST_SCHEMA = "RetainedFinalShortlistV1"
RETAINED_FINAL_RECEIPTS_SCHEMA = "RetainedFinalEndpointReceiptsV1"
RETAINED_FINAL_ARTIFACT_DIRNAME = "retained_final"
RETAINED_FINAL_SHORTLIST_FILENAME = "retained_final_shortlist.json"
RETAINED_FINAL_RECEIPTS_FILENAME = "retained_final_endpoint_receipts.json"
_SEAL_REQUEST_KEYS = ("rank", "worker_id", "proposal_id", "selection_val_accuracy", "checkpoint_identity")
_SELECTION_KEYS = _SEAL_REQUEST_KEYS + ("effective_seed",)
_SEAL_METADATA_KEYS = ("effective_seed", "state_sha256", "checkpoint_path")


def retained_final_artifact_dir(logger: Any) -> Path:
    run_dir = getattr(logger, "run_dir", None)
    if run_dir is None:
        raise ValueError("final_test_top_k>1 requires a run-scoped logger (ctx.logger.run_dir) for retained artifacts")
    return Path(run_dir).resolve() / RETAINED_FINAL_ARTIFACT_DIRNAME


def freeze_final_topk_selections(
    *, final_test_top_k: int, successful_results: Sequence[Any], base_final_seed: int
) -> list[dict[str, Any]]:
    from swiftgnas.runtime.method.paper_runtime import effective_final_seed_v1

    if isinstance(final_test_top_k, bool) or not isinstance(final_test_top_k, int) or final_test_top_k < 1:
        raise ValueError("final TestTopK requires a positive integer K")
    proposal_ids = [str(item.proposal_id) for item in successful_results]
    if len(set(proposal_ids)) != len(proposal_ids):
        raise ValueError("complete F vector contains duplicate proposal ids")
    if len(successful_results) < final_test_top_k:
        raise ValueError(
            f"final_test_top_k exceeds the complete successful F vector (k={final_test_top_k}, successes={len(successful_results)})"
        )
    ranked = sorted(successful_results, key=lambda item: (-float(item.validation_accuracy), str(item.proposal_id)))
    selections: list[dict[str, Any]] = []
    for rank, item in enumerate(ranked[:final_test_top_k], start=1):
        proposal_id = str(item.proposal_id)
        accuracy = float(item.validation_accuracy)
        if isinstance(item.worker_id, bool) or not isinstance(item.worker_id, int) or item.worker_id < 0:
            raise ValueError("frozen final Top-K selection requires a non-negative integer worker id")
        if not math.isfinite(accuracy):
            raise ValueError("frozen final Top-K selection requires a finite validation accuracy")
        selections.append(
            {
                "rank": rank,
                "worker_id": int(item.worker_id),
                "proposal_id": proposal_id,
                "selection_val_accuracy": accuracy,
                "checkpoint_identity": str(item.checkpoint_identity),
                "effective_seed": int(effective_final_seed_v1(int(base_final_seed), proposal_id)),
            }
        )
    return selections


def evaluate_final_topk_endpoint(
    *,
    backend: Any,
    selections: Sequence[Mapping[str, Any]],
    artifact_dir: str | Path,
    final_epochs: int,
    eval_device: str | None,
    eval_streaming: Any,
) -> dict[str, Any]:
    frozen = _validate_frozen_selections(selections)
    directory = Path(artifact_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / RETAINED_FINAL_SHORTLIST_FILENAME).exists() or (
        directory / RETAINED_FINAL_RECEIPTS_FILENAME
    ).exists():
        raise ValueError("retained final endpoint evidence already exists; refusing to overwrite or re-test")
    atomic_write_json(
        directory / RETAINED_FINAL_SHORTLIST_FILENAME,
        {
            "schema": RETAINED_FINAL_SHORTLIST_SCHEMA,
            "schema_version": 1,
            "selection_source": FINAL_TOPK_SELECTION_SOURCE,
            "selection_contract": FINAL_TOPK_SELECTION_CONTRACT,
            "k": len(frozen),
            "persisted_before_endpoint": True,
            "members": [dict(item) for item in frozen],
        },
    )
    journal: dict[str, Any] = {
        "schema": RETAINED_FINAL_RECEIPTS_SCHEMA,
        "schema_version": 1,
        "selection_source": FINAL_TOPK_SELECTION_SOURCE,
        "k": len(frozen),
        "seal_status": "pending",
        "members": [{**_receipt_identity(item), "status": "frozen"} for item in frozen],
    }
    _write_receipts(directory, journal)
    try:
        sealed_metadata = backend.seal_retained_final_candidates(
            [{key: item[key] for key in _SEAL_REQUEST_KEYS} for item in frozen]
        )
        sealed = _bind_sealed_metadata(frozen, sealed_metadata)
    except BaseException as error:
        journal["seal_status"] = "failed"
        journal["seal_error"] = f"{type(error).__name__}: {error}"
        _write_receipts(directory, journal)
        raise
    journal["seal_status"] = "sealed"
    for receipt, metadata in zip(journal["members"], sealed, strict=True):
        receipt.update(metadata)
    _write_receipts(directory, journal)
    members: list[dict[str, Any]] = []
    for index, (selection, metadata) in enumerate(zip(frozen, sealed, strict=True)):
        receipt = journal["members"][index]
        receipt["status"] = "started"
        receipt["started_at_seconds"] = time.time()
        _write_receipts(directory, journal)
        started = time.perf_counter()
        try:
            row = backend.evaluate_retained_final_candidate(
                worker_id=int(selection["worker_id"]),
                proposal_id=selection["proposal_id"],
                checkpoint_identity=selection["checkpoint_identity"],
                eval_device=eval_device,
            )
            member = _final_topk_member(
                selection=selection,
                sealed=metadata,
                row=row,
                wall_seconds=time.perf_counter() - started,
                final_epochs=final_epochs,
                eval_streaming=eval_streaming,
            )
        except BaseException as error:
            receipt["status"] = "failed"
            receipt["failed_at_seconds"] = time.time()
            receipt["endpoint_wall_seconds"] = time.perf_counter() - started
            receipt["failure_type"] = type(error).__name__
            receipt["failure"] = str(error)
            _write_receipts(directory, journal)
            raise
        receipt["status"] = "returned"
        receipt["returned_at_seconds"] = time.time()
        receipt["endpoint_wall_seconds"] = float(member["endpoint_wall_seconds"])
        receipt["endpoint_eval_seconds"] = float(member["endpoint_eval_seconds"])
        _write_receipts(directory, journal)
        members.append(member)
    return {
        "schema": FINAL_TOPK_TEST_ENDPOINT_SCHEMA,
        "schema_version": 1,
        "k": len(members),
        "selection_source": FINAL_TOPK_SELECTION_SOURCE,
        "members": members,
    }


def _write_receipts(artifact_dir: Path, journal: Mapping[str, Any]) -> None:
    atomic_write_json(artifact_dir / RETAINED_FINAL_RECEIPTS_FILENAME, journal)


def _receipt_identity(selection: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "rank": int(selection["rank"]),
        "worker_id": int(selection["worker_id"]),
        "proposal_id": str(selection["proposal_id"]),
        "checkpoint_identity": str(selection["checkpoint_identity"]),
        "selection_val_accuracy": float(selection["selection_val_accuracy"]),
    }


def _validate_frozen_selections(selections: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not selections:
        raise ValueError("final Top-K endpoint requires a non-empty frozen shortlist")
    frozen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for expected_rank, item in enumerate(selections, start=1):
        if not isinstance(item, Mapping) or set(item) != set(_SELECTION_KEYS):
            raise ValueError("frozen final Top-K selection must carry exactly the frozen selection fields")
        proposal_id = item["proposal_id"]
        checkpoint_identity = item["checkpoint_identity"]
        accuracy = item["selection_val_accuracy"]
        seed = item["effective_seed"]
        if isinstance(item["rank"], bool) or item["rank"] != expected_rank:
            raise ValueError("frozen final Top-K selection ranks must be contiguous from one")
        if not isinstance(proposal_id, str) or not proposal_id or proposal_id in seen:
            raise ValueError("frozen final Top-K selection requires unique non-empty proposal ids")
        if not isinstance(checkpoint_identity, str) or not checkpoint_identity:
            raise ValueError(f"frozen final Top-K selection for {proposal_id} lacks a checkpoint identity")
        if isinstance(accuracy, bool) or not isinstance(accuracy, (int, float)) or (not math.isfinite(float(accuracy))):
            raise ValueError(f"frozen final Top-K selection for {proposal_id} lacks a finite validation accuracy")
        if isinstance(item["worker_id"], bool) or not isinstance(item["worker_id"], int) or item["worker_id"] < 0:
            raise ValueError(f"frozen final Top-K selection for {proposal_id} lacks a non-negative worker id")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"frozen final Top-K selection for {proposal_id} lacks an effective seed")
        seen.add(proposal_id)
        frozen.append(
            {
                "rank": expected_rank,
                "worker_id": int(item["worker_id"]),
                "proposal_id": proposal_id,
                "selection_val_accuracy": float(accuracy),
                "checkpoint_identity": checkpoint_identity,
                "effective_seed": int(seed),
            }
        )
    return frozen


def _bind_sealed_metadata(
    frozen: Sequence[Mapping[str, Any]], sealed_metadata: Sequence[Mapping[str, Any]] | Any
) -> list[dict[str, Any]]:
    if (
        not isinstance(sealed_metadata, Sequence)
        or isinstance(sealed_metadata, (str, bytes))
        or len(sealed_metadata) != len(frozen)
    ):
        raise ValueError("retained final seal did not return one authenticated state per frozen member")
    bound: list[dict[str, Any]] = []
    for selection, metadata in zip(frozen, sealed_metadata, strict=True):
        if not isinstance(metadata, Mapping):
            raise ValueError("retained final seal returned a non-mapping member")
        seed = metadata.get("effective_seed")
        state_sha256 = metadata.get("state_sha256")
        checkpoint_path = metadata.get("checkpoint_path")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed != selection["effective_seed"]:
            raise ValueError(f"retained final seal effective seed mismatch for {selection['proposal_id']}")
        if not _is_sha256(state_sha256):
            raise ValueError(f"retained final seal lacks the original state digest for {selection['proposal_id']}")
        if not isinstance(checkpoint_path, str) or not checkpoint_path:
            raise ValueError(f"retained final seal lacks the state path for {selection['proposal_id']}")
        for key in ("rank", "worker_id", "proposal_id", "checkpoint_identity"):
            if key in metadata and metadata[key] != selection[key]:
                raise ValueError(f"retained final seal {key} mismatch for {selection['proposal_id']}")
        bound.append(
            {
                "effective_seed": int(seed),
                "state_sha256": state_sha256,
                "checkpoint_path": checkpoint_path,
                **(
                    {"checkpoint_file_sha256": metadata["checkpoint_file_sha256"]}
                    if _is_sha256(metadata.get("checkpoint_file_sha256"))
                    else {}
                ),
            }
        )
    return bound


def _final_topk_member(
    *,
    selection: Mapping[str, Any],
    sealed: Mapping[str, Any],
    row: Mapping[str, Any],
    wall_seconds: float,
    final_epochs: int,
    eval_streaming: Any,
) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise TypeError("retained final candidate evaluation returned a non-mapping payload")
    if (
        row.get("proposal_id") != selection["proposal_id"]
        or row.get("checkpoint_identity") != selection["checkpoint_identity"]
    ):
        raise ValueError("retained final candidate endpoint returned a different F model identity")
    if row.get("state_sha256") != sealed["state_sha256"]:
        raise ValueError("retained final candidate endpoint state digest differs from the sealed original state")
    if row.get("checkpoint_path", sealed["checkpoint_path"]) != sealed["checkpoint_path"]:
        raise ValueError("retained final candidate endpoint state path differs from the sealed original state")
    if "effective_seed" in row and row["effective_seed"] != sealed["effective_seed"]:
        raise ValueError("retained final candidate endpoint effective seed differs from the sealed selection")
    for key in ("validation_accuracy", "test_accuracy", "eval_seconds"):
        value = row.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(float(value))):
            raise ValueError(f"retained final candidate endpoint lacks numeric {key}")
    observation = row.get("eval_timing")
    if observation is not None:
        validate_eval_timing_observation(observation)
    member: dict[str, Any] = {
        "rank": int(selection["rank"]),
        "worker_id": int(selection["worker_id"]),
        "effective_seed": int(sealed["effective_seed"]),
        "proposal_id": selection["proposal_id"],
        "selection_val_accuracy": float(selection["selection_val_accuracy"]),
        "endpoint_val_accuracy": float(row["validation_accuracy"]),
        "test_accuracy": float(row["test_accuracy"]),
        "checkpoint_identity": selection["checkpoint_identity"],
        "state_sha256": str(sealed["state_sha256"]),
        "checkpoint_path": str(sealed["checkpoint_path"]),
        **({"checkpoint_file_sha256": sealed["checkpoint_file_sha256"]} if "checkpoint_file_sha256" in sealed else {}),
        "final_epochs": int(final_epochs),
        "endpoint_wall_seconds": float(wall_seconds),
        "endpoint_eval_seconds": float(row["eval_seconds"]),
        "endpoint_eval_seconds_source": "retained_f_candidate_eval_timer_v1",
        "search_and_selection_test_free": True,
        **bind_streaming_inference(eval_streaming, row),
    }
    if observation is not None:
        member["endpoint_eval_timing"] = dict(observation)
    return member


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all((character in "0123456789abcdef" for character in value))
