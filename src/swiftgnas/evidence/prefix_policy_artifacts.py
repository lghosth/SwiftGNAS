from __future__ import annotations
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ARTIFACT_SCHEMA_VERSION = 1
PROPOSAL_ARTIFACT = "prefix_policy_proposals.jsonl"
ROUND_ARTIFACT = "prefix_policy_rounds.jsonl"
C3_DECISION_ARTIFACT = "c3-decisions.jsonl"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class JsonlWatermark:
    byte_offset: int
    record_count: int

    def __post_init__(self) -> None:
        if any(
            (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in (self.byte_offset, self.record_count)
            )
        ):
            raise ValueError("JSONL watermark values must be non-negative integers")

    def to_dict(self) -> dict[str, int]:
        return {"byte_offset": self.byte_offset, "record_count": self.record_count}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> JsonlWatermark:
        return cls(byte_offset=int(payload["byte_offset"]), record_count=int(payload["record_count"]))


class StrictJsonlSink:
    def __init__(
        self,
        path: str | Path,
        *,
        schema_version: int = ARTIFACT_SCHEMA_VERSION,
        append: bool = True,
        exclusive_create: bool = False,
    ) -> None:
        self.path = Path(path)
        self.schema_version = int(schema_version)
        if exclusive_create and append:
            raise ValueError("exclusive_create is incompatible with append mode")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            mode = "x" if exclusive_create else "a" if append else "w"
            self._handle = self.path.open(mode, encoding="utf-8")
        except Exception as exc:
            raise OSError(f"could not open strict JSONL sink {self.path}: {exc}") from exc
        self._closed = False
        self._record_count = 0
        try:
            if append:
                self._record_count = sum((1 for _ in self.path.open("r", encoding="utf-8")))
        except Exception as exc:
            self._handle.close()
            raise OSError(f"could not inspect strict JSONL sink {self.path}: {exc}") from exc

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def watermark(self) -> JsonlWatermark:
        if self._closed:
            offset = self.path.stat().st_size
        else:
            offset = int(os.fstat(self._handle.fileno()).st_size)
        return JsonlWatermark(byte_offset=offset, record_count=self._record_count)

    def write(self, record: Mapping[str, Any]) -> JsonlWatermark:
        if self._closed:
            raise OSError(f"strict JSONL sink {self.path} is already closed")
        if not isinstance(record, Mapping):
            raise TypeError("strict JSONL records must be mappings")
        payload = dict(record)
        payload.setdefault("schema_version", self.schema_version)
        try:
            line = canonical_json(payload) + "\n"
            self._handle.write(line)
            self._handle.flush()
            os.fsync(self._handle.fileno())
        except Exception as exc:
            raise OSError(f"strict JSONL write failed for {self.path}: {exc}") from exc
        self._record_count += 1
        return self.watermark

    def flush(self) -> None:
        if self._closed:
            raise OSError(f"strict JSONL sink {self.path} is already closed")
        try:
            self._handle.flush()
            os.fsync(self._handle.fileno())
        except Exception as exc:
            raise OSError(f"strict JSONL flush/fsync failed for {self.path}: {exc}") from exc

    def close(self) -> JsonlWatermark:
        if self._closed:
            return self.watermark
        error: Exception | None = None
        try:
            self._handle.flush()
            os.fsync(self._handle.fileno())
        except Exception as exc:
            error = OSError(f"strict JSONL close flush/fsync failed for {self.path}: {exc}")
        try:
            self._handle.close()
        except Exception as exc:
            error = OSError(f"strict JSONL close failed for {self.path}: {exc}")
        self._closed = True
        if error is not None:
            raise error
        return self.watermark

    def __enter__(self) -> StrictJsonlSink:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        self.close()
        return False


class C3DecisionArtifactSinkV1:
    def __init__(self, root: str | Path, *, append: bool = True) -> None:
        self._sink = StrictJsonlSink(Path(root) / C3_DECISION_ARTIFACT, append=append)

    @property
    def path(self) -> Path:
        return self._sink.path

    @property
    def closed(self) -> bool:
        return self._sink.closed

    @property
    def watermark(self) -> JsonlWatermark:
        return self._sink.watermark

    def _write_atomic(self, payload: Mapping[str, Any]) -> JsonlWatermark:
        watermark = self._sink.watermark
        try:
            return self._sink.write(payload)
        except BaseException as exc:
            try:
                self._sink._handle.seek(watermark.byte_offset)
                self._sink._handle.truncate()
                self._sink._handle.flush()
                os.fsync(self._sink._handle.fileno())
                self._sink._record_count = watermark.record_count
            except BaseException as rollback_exc:
                raise OSError(f"C3 artifact publication failed and rollback failed: {rollback_exc}") from exc
            raise

    def write_artifact(self, record: Mapping[str, Any]) -> JsonlWatermark:
        payload = dict(record)
        required = {
            "schema",
            "schema_version",
            "round_id",
            "attempt_id",
            "arm_identity",
            "profile_identity",
            "preset_identity",
            "fidelity_mode",
            "proposal_vector",
            "phase_a_observation_vector",
            "canonical_ranking",
            "decision_vector",
            "requested",
            "achieved",
            "per_prefix_counts",
            "per_context_targets",
            "floor_rescued_proposal_ids",
            "inactive_or_noop_reason",
            "c3_config_payload",
            "c3_decision_payload",
            "c3_decision_digest",
            "c3_cost_signal",
            "placement_cost_estimate",
            "cost_boundaries",
            "final_survivor_vector",
            "publication_status",
            "artifact_digest",
        }
        missing = required - set(payload)
        if missing:
            raise ValueError(f"C3 fidelity artifact is incomplete: missing={sorted(missing)!r}")
        if payload["schema"] != "C3FidelityArtifactV1" or int(payload["schema_version"]) != 1:
            raise ValueError("unsupported C3 fidelity artifact schema")
        if payload["publication_status"] != "published":
            raise ValueError("C3 fidelity artifact must be published atomically")
        proposal_ids = [str(item.get("proposal_id", "")) for item in payload["proposal_vector"]]
        proposal_prefixes = {
            str(item.get("proposal_id", "")): str(item.get("prefix_fingerprint", ""))
            for item in payload["proposal_vector"]
        }
        if any((not item for item in proposal_ids)) or len(proposal_ids) != len(set(proposal_ids)):
            raise ValueError("C3 fidelity artifact proposal vector is empty or contains duplicates")
        observation_ids = [str(item.get("proposal_id", "")) for item in payload["phase_a_observation_vector"]]
        decision_ids = [str(item.get("proposal_id", "")) for item in payload["decision_vector"]]
        survivor_ids = [str(item) for item in payload["final_survivor_vector"]]
        disabled = payload["inactive_or_noop_reason"] == "c3_disabled_by_preset"
        if disabled:
            if observation_ids or decision_ids:
                raise ValueError("disabled C3 artifact cannot contain Phase-A or decision rows")
            if set(survivor_ids) != set(proposal_ids):
                raise ValueError("disabled C3 artifact must keep the complete proposal vector")
        elif set(observation_ids) != set(proposal_ids) or set(decision_ids) != set(proposal_ids):
            raise ValueError("C3 fidelity artifact contains a partial or unknown logical vector")
        else:
            expected_survivors = {
                str(item.get("proposal_id", "")) for item in payload["decision_vector"] if bool(item.get("keep"))
            }
            if set(survivor_ids) != expected_survivors:
                raise ValueError("C3 fidelity artifact survivor vector differs from the decision vector")
        if len(observation_ids) != len(set(observation_ids)) or len(decision_ids) != len(set(decision_ids)):
            raise ValueError("C3 fidelity artifact contains duplicate observation/decision proposals")
        observations_by_id = {
            str(item.get("proposal_id", "")): dict(item) for item in payload["phase_a_observation_vector"]
        }
        decisions_by_id = {str(item.get("proposal_id", "")): dict(item) for item in payload["decision_vector"]}
        for proposal_id, observation in observations_by_id.items():
            if str(observation.get("prefix_fingerprint", "")) != proposal_prefixes[proposal_id]:
                raise ValueError("C3 observation prefix differs from the proposal vector")
        for proposal_id, decision in decisions_by_id.items():
            observation = observations_by_id[proposal_id]
            if str(decision.get("prefix_fingerprint", "")) != proposal_prefixes[proposal_id]:
                raise ValueError("C3 decision prefix differs from the proposal vector")
            if digest_json(observation) != decision.get("observation_digest"):
                raise ValueError("C3 decision observation digest mismatch")
            expected_ranking_key = [
                -float(observation["proxy_score"]),
                float(observation["c3_cost_signal"]["value"]),
                proposal_id,
            ]
            if decision.get("ranking_key") != expected_ranking_key:
                raise ValueError("C3 decision ranking key differs from the Phase-A observation")
        ranking_ids = [str(item.get("proposal_id", "")) for item in payload["canonical_ranking"]]
        if not disabled and (len(ranking_ids) != len(set(ranking_ids)) or set(ranking_ids) != set(proposal_ids)):
            raise ValueError("C3 fidelity artifact canonical ranking vector is incomplete or duplicate")
        if not disabled:
            ranking_by_id = {str(item.get("proposal_id", "")): dict(item) for item in payload["canonical_ranking"]}
            for proposal_id, ranking in ranking_by_id.items():
                decision = decisions_by_id[proposal_id]
                if (
                    ranking.get("ranking_context") != decision.get("ranking_context")
                    or ranking.get("ranking_position") != decision.get("ranking_position")
                    or ranking.get("ranking_key") != decision.get("ranking_key")
                ):
                    raise ValueError("C3 canonical ranking differs from the decision vector")
        if len(survivor_ids) != len(set(survivor_ids)) or not set(survivor_ids).issubset(proposal_ids):
            raise ValueError("C3 fidelity artifact survivor vector is duplicate or unknown")
        if digest_json(payload["c3_decision_payload"]) != payload["c3_decision_digest"]:
            raise ValueError("C3 fidelity artifact decision digest mismatch")
        decision_payload = dict(payload["c3_decision_payload"])
        if not disabled:
            if digest_json(payload["c3_config_payload"]) != decision_payload.get("config_digest"):
                raise ValueError("C3 fidelity artifact config digest mismatch")
            granularity = str(dict(decision_payload.get("policy", {})).get("granularity", ""))
            ranked_contexts: dict[tuple[str, ...], list[tuple[list[Any], str]]] = {}
            for proposal_id, decision in decisions_by_id.items():
                observation = observations_by_id[proposal_id]
                expected_context = (
                    [proposal_prefixes[proposal_id]] if granularity == "prefix_only" else list(observation["context"])
                )
                if decision.get("ranking_context") != expected_context:
                    raise ValueError("C3 ranking context differs from the policy granularity")
                ranked_contexts.setdefault(tuple(expected_context), []).append(
                    (list(decision["ranking_key"]), proposal_id)
                )
            for entries in ranked_contexts.values():
                for position, (_, proposal_id) in enumerate(sorted(entries, key=lambda item: tuple(item[0]))):
                    if decisions_by_id[proposal_id].get("ranking_position") != position:
                        raise ValueError("C3 ranking position differs from canonical ranking")
            if decision_payload.get("decisions") != payload["decision_vector"]:
                raise ValueError("C3 decision payload differs from the artifact decision vector")
            if decision_payload.get("per_prefix_counts") != payload["per_prefix_counts"]:
                raise ValueError("C3 decision payload differs from artifact per-prefix counts")
            if decision_payload.get("per_context_targets") != payload["per_context_targets"]:
                raise ValueError("C3 decision payload differs from artifact per-context targets")
            if decision_payload.get("floor_rescued_proposal_ids") != payload["floor_rescued_proposal_ids"]:
                raise ValueError("C3 decision payload differs from artifact floor rescue")
            if decision_payload.get("input_digest") != digest_json(payload["phase_a_observation_vector"]):
                raise ValueError("C3 decision input digest differs from the observation vector")
            requested = dict(payload["requested"])
            achieved = dict(payload["achieved"])
            if (
                requested.get("prune_count") != decision_payload.get("requested_prune_count")
                or requested.get("downsample_prune_count") != decision_payload.get("requested_downsample_prune_count")
                or achieved.get("prune_count") != decision_payload.get("achieved_prune_count")
                or (achieved.get("downsample_prune_count") != decision_payload.get("achieved_downsample_prune_count"))
                or (achieved.get("saved_continuation_count") != decision_payload.get("achieved_prune_count"))
            ):
                raise ValueError("C3 requested/achieved accounting differs from the decision payload")
        c3_signal = dict(payload["c3_cost_signal"])
        placement = dict(payload["placement_cost_estimate"])
        if c3_signal.get("schema") != "c3_cost_signal_v1":
            raise ValueError("C3 fidelity artifact has wrong cost-signal schema")
        if placement.get("schema") != "placement_cost_estimate_v1":
            raise ValueError("C3 fidelity artifact has wrong placement-estimate schema")
        if placement.get("logical_c3_influence") is not False:
            raise ValueError("placement estimate must not influence logical C3")
        signal_vector = list(c3_signal.get("vector", []))
        placement_vector = list(placement.get("vector", []))
        for signal in signal_vector:
            signal_payload = dict(signal)
            signal_digest = signal_payload.pop("signal_digest", None)
            if digest_json(signal_payload) != signal_digest:
                raise ValueError("C3 cost signal digest mismatch")
        placement_ids = [str(item.get("proposal_id", "")) for item in placement_vector]
        if len(placement_ids) != len(set(placement_ids)) or set(placement_ids) != set(proposal_ids):
            raise ValueError("placement cost estimate vector differs from the proposal vector")
        for estimate in placement_vector:
            estimate_payload = dict(estimate)
            estimate_digest = estimate_payload.pop("estimate_digest", None)
            if digest_json(estimate_payload) != estimate_digest:
                raise ValueError("placement cost estimate digest mismatch")
        expected_signal_vector = [dict(item["c3_cost_signal"]) for item in payload["phase_a_observation_vector"]]
        if signal_vector != expected_signal_vector:
            raise ValueError("C3 cost signal vector differs from Phase-A observations")
        if digest_json(signal_vector) != c3_signal.get("vector_digest"):
            raise ValueError("C3 cost signal vector digest mismatch")
        if not disabled and decision_payload.get("cost_signal_vector_digest") != c3_signal.get("vector_digest"):
            raise ValueError("C3 decision cost-signal digest differs from the artifact")
        if digest_json(placement_vector) != placement.get("vector_digest"):
            raise ValueError("placement cost estimate vector digest mismatch")
        expected_artifact_digest = digest_json(
            {key: value for key, value in payload.items() if key != "artifact_digest"}
        )
        if payload["artifact_digest"] != expected_artifact_digest:
            raise ValueError("C3 fidelity artifact digest mismatch")
        from swiftgnas.c3.post_phase_a_c3 import validate_c3_artifact_semantics_v1

        validate_c3_artifact_semantics_v1(payload)
        return self._write_atomic(payload)

    def write_attempt_failure(self, record: Mapping[str, Any]) -> JsonlWatermark:
        payload = dict(record)
        required = {
            "schema",
            "schema_version",
            "round_id",
            "round_id_candidates",
            "attempt_id",
            "arm_identity",
            "profile_identity",
            "fidelity_mode",
            "proposal_count",
            "proposal_vector_digest",
            "failure_stage",
            "attempt_status",
            "published_artifact_digest",
            "c3_decision_digest",
            "error_type",
            "error_digest",
            "record_digest",
        }
        missing = required - set(payload)
        if missing:
            raise ValueError(f"C3 attempt failure record is incomplete: missing={sorted(missing)!r}")
        if payload["schema"] != "C3AttemptFailureV1" or int(payload["schema_version"]) != 1:
            raise ValueError("unsupported C3 attempt failure schema")
        if payload["attempt_status"] != "failed":
            raise ValueError("C3 attempt failure record must have failed status")
        if payload["failure_stage"] not in {"preparation_validation", "post_preparation", "post_publication"}:
            raise ValueError("C3 attempt failure record has invalid failure stage")
        if not isinstance(payload["proposal_count"], int) or payload["proposal_count"] < 0:
            raise ValueError("C3 attempt failure record has invalid proposal count")
        if not isinstance(payload["proposal_vector_digest"], str) or not payload["proposal_vector_digest"]:
            raise ValueError("C3 attempt failure record lacks proposal provenance")
        if payload["failure_stage"] == "post_publication" and (
            payload["published_artifact_digest"] is None or payload["c3_decision_digest"] is None
        ):
            raise ValueError("post-publication failure must link the published C3 artifact")
        if payload["failure_stage"] != "post_publication" and (
            payload["published_artifact_digest"] is not None or payload["c3_decision_digest"] is not None
        ):
            raise ValueError("pre-publication failure cannot claim a published C3 artifact")
        expected = digest_json({key: value for key, value in payload.items() if key != "record_digest"})
        if payload["record_digest"] != expected:
            raise ValueError("C3 attempt failure record digest mismatch")
        return self._write_atomic(payload)

    def close(self) -> JsonlWatermark:
        return self._sink.close()


class _ValidationOnlyC3Sink:
    @staticmethod
    def _write_atomic(payload: Mapping[str, Any]) -> JsonlWatermark:
        return JsonlWatermark(0, 0)


def validate_c3_artifact_record(record: Mapping[str, Any]) -> None:
    sink: Any = _ValidationOnlyC3Sink()
    C3DecisionArtifactSinkV1.write_artifact(sink, record)


def validate_c3_attempt_failure_record(record: Mapping[str, Any]) -> None:
    sink: Any = _ValidationOnlyC3Sink()
    C3DecisionArtifactSinkV1.write_attempt_failure(sink, record)


def read_jsonl(
    path: str | Path, *, watermark: JsonlWatermark | Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)
    wm = None
    if watermark is not None:
        wm = watermark if isinstance(watermark, JsonlWatermark) else JsonlWatermark.from_dict(watermark)
        if file_path.stat().st_size < wm.byte_offset:
            raise ValueError(f"JSONL file {file_path} is shorter than its committed watermark")
    limit = wm.byte_offset if wm is not None else file_path.stat().st_size
    records: list[dict[str, Any]] = []
    with file_path.open("rb") as handle:
        raw = handle.read(limit)
    if wm is not None and len(raw) != wm.byte_offset:
        raise ValueError(f"could not read committed JSONL watermark for {file_path}")
    if raw and (not raw.endswith(b"\n")):
        raise ValueError(f"committed JSONL watermark for {file_path} ends mid-record")
    for line_number, line in enumerate(raw.splitlines(), 1):
        try:
            payload = json.loads(line.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"malformed JSONL record {file_path}:{line_number}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"JSONL record {file_path}:{line_number} must be an object")
        records.append(payload)
    if wm is not None and len(records) != wm.record_count:
        raise ValueError(
            f"JSONL record watermark mismatch for {file_path}: expected {wm.record_count}, got {len(records)}"
        )
    return records


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "C3_DECISION_ARTIFACT",
    "JsonlWatermark",
    "validate_c3_artifact_record",
    "validate_c3_attempt_failure_record",
    "StrictJsonlSink",
    "C3DecisionArtifactSinkV1",
    "canonical_json",
    "digest_json",
    "read_jsonl",
]
