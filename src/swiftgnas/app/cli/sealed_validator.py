from __future__ import annotations
from typing import Any, cast
import math
from collections.abc import Mapping

_SEALED_OUTPUT_FORBIDDEN_KEYS = frozenset(
    {
        "baseline_parallel",
        "baseline_time_seconds",
        "full_train_rl_comparison",
        "baseline_top1_test",
        "baseline_trained",
        "bank_baseline_arm",
        "final_test",
        "full_test_score",
        "qstar_baseline_parallel",
        "qstar_path",
        "regret_vs_bank",
        "speedup",
        "speedup_vs_bank",
        "test_accuracy",
        "test_regret_pp",
        "top1_test",
    }
)
_SEALED_FINAL_TOPK_WRAPPER_SCHEMA = "FinalTopKTestEndpointV1"
_SEALED_FINAL_TOPK_MEMBER_IDENTITY_KEYS = (
    "rank",
    "worker_id",
    "effective_seed",
    "proposal_id",
    "selection_val_accuracy",
    "checkpoint_identity",
    "state_sha256",
    "checkpoint_path",
)
_SEALED_FINAL_TOPK_MEMBER_TEST_KEY = "test_accuracy"


def _verify_sealed_endpoint_inference(inference: Any) -> None:
    from swiftgnas.execution.eval_streaming import streaming_inference_receipt

    if not isinstance(inference, dict) or not isinstance(inference.get("chunks"), dict):
        raise ValueError("invalid sealed endpoint inference metadata")
    expected = streaming_inference_receipt({"implementation": inference.get("implementation"), **inference["chunks"]})
    if expected["inference"] != inference:
        raise ValueError("unexpected sealed endpoint inference metadata")


def _validate_sealed_final_topk_member(member: Any, *, width: int, index: int) -> None:
    if not isinstance(member, dict):
        raise ValueError("final_topk_test_endpoint members must be objects")
    for key in _SEALED_FINAL_TOPK_MEMBER_IDENTITY_KEYS:
        if key not in member:
            raise ValueError(f"final_topk_test_endpoint member {index} is missing {key!r}")
    rank = member["rank"]
    if isinstance(rank, bool) or not isinstance(rank, int) or (not 1 <= rank <= width):
        raise ValueError("final_topk_test_endpoint member rank is outside the authorized width")
    worker_id = member["worker_id"]
    if isinstance(worker_id, bool) or not isinstance(worker_id, int) or worker_id < 0:
        raise ValueError("final_topk_test_endpoint member worker_id must be a non-negative integer")
    effective_seed = member["effective_seed"]
    if isinstance(effective_seed, bool) or not isinstance(effective_seed, int):
        raise ValueError("final_topk_test_endpoint member effective_seed must be an integer")
    for key in ("proposal_id", "checkpoint_identity", "state_sha256", "checkpoint_path"):
        if not isinstance(member[key], str) or not member[key]:
            raise ValueError(f"final_topk_test_endpoint member {key} must be a non-empty string")
    selection_val_accuracy = member["selection_val_accuracy"]
    if (
        isinstance(selection_val_accuracy, bool)
        or not isinstance(selection_val_accuracy, (int, float))
        or (not math.isfinite(float(selection_val_accuracy)))
    ):
        raise ValueError("final_topk_test_endpoint member selection_val_accuracy must be finite")
    test_accuracy = member.get(_SEALED_FINAL_TOPK_MEMBER_TEST_KEY)
    if test_accuracy is not None and (
        isinstance(test_accuracy, bool)
        or not isinstance(test_accuracy, (int, float))
        or (not math.isfinite(float(test_accuracy)))
        or (not 0.0 <= float(test_accuracy) <= 1.0)
    ):
        raise ValueError("final_topk_test_endpoint member test_accuracy must be a finite accuracy in [0, 1]")
    if "inference" in member:
        _verify_sealed_endpoint_inference(member["inference"])


def _scrub_authorized_final_topk_wrapper(wrapper: dict[str, Any], *, authorized_width: int) -> None:
    schema_version = wrapper.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != 1:
        raise ValueError("final_topk_test_endpoint schema_version must be 1")
    if wrapper.get("selection_source") != "F_validation":
        raise ValueError("final_topk_test_endpoint selection_source must be 'F_validation'")
    width = wrapper.get("k")
    if isinstance(width, bool) or not isinstance(width, int) or width != authorized_width:
        raise ValueError("final_topk_test_endpoint k differs from the authorized final_test_top_k")
    members = wrapper.get("members")
    if not isinstance(members, list) or not members:
        raise ValueError("final_topk_test_endpoint requires at least one member")
    if len(members) > authorized_width:
        raise ValueError("final_topk_test_endpoint has more members than the authorized k")
    ranks: list[int] = []
    for index, member in enumerate(members):
        _validate_sealed_final_topk_member(member, width=authorized_width, index=index)
        member = cast(dict[str, Any], member)
        ranks.append(member["rank"])
        for member_key in list(member):
            if member_key == _SEALED_FINAL_TOPK_MEMBER_TEST_KEY:
                continue
            if member_key in _SEALED_OUTPUT_FORBIDDEN_KEYS:
                member.pop(member_key, None)
            elif isinstance(member[member_key], (dict, list)):
                _drop_sealed_output_keys(member[member_key])
    if len(set(ranks)) != len(ranks):
        raise ValueError("final_topk_test_endpoint member ranks must be unique")
    if "inference" in wrapper:
        _verify_sealed_endpoint_inference(wrapper["inference"])


def _drop_sealed_output_keys(
    value: Any, *, allow_champion_test_endpoint: bool = False, authorized_final_topk_k: int | None = None
) -> None:
    if isinstance(value, dict):
        for key in list(value):
            if key == "champion_test_endpoint":
                endpoint = value[key]
                if isinstance(endpoint, bool):
                    continue
                if (
                    not allow_champion_test_endpoint
                    or not isinstance(endpoint, dict)
                    or endpoint.get("schema") != "ChampionTestEndpointV1"
                ):
                    value.pop(key, None)
                else:
                    if "inference" in endpoint:
                        _verify_sealed_endpoint_inference(endpoint["inference"])
                    allowed = {
                        "inference",
                        "schema",
                        "schema_version",
                        "proposal_id",
                        "selection_val_accuracy",
                        "endpoint_val_accuracy",
                        "test_accuracy",
                        "checkpoint_identity",
                        "protocol",
                        "final_epochs",
                        "endpoint_wall_seconds",
                        "endpoint_eval_seconds",
                        "endpoint_eval_seconds_source",
                        "endpoint_eval_timing",
                        "search_and_selection_test_free",
                    }
                    if authorized_final_topk_k is not None:
                        allowed.add("state_sha256")
                    value[key] = {name: item for name, item in endpoint.items() if name in allowed}
                continue
            if key == "final_topk_test_endpoint":
                endpoint = value[key]
                if (
                    authorized_final_topk_k is None
                    or not isinstance(endpoint, dict)
                    or endpoint.get("schema") != _SEALED_FINAL_TOPK_WRAPPER_SCHEMA
                ):
                    value.pop(key, None)
                else:
                    _scrub_authorized_final_topk_wrapper(endpoint, authorized_width=authorized_final_topk_k)
                continue
            if key in _SEALED_OUTPUT_FORBIDDEN_KEYS:
                value.pop(key, None)
            else:
                _drop_sealed_output_keys(
                    value[key],
                    allow_champion_test_endpoint=allow_champion_test_endpoint,
                    authorized_final_topk_k=authorized_final_topk_k,
                )
    elif isinstance(value, list):
        for item in value:
            _drop_sealed_output_keys(
                item,
                allow_champion_test_endpoint=allow_champion_test_endpoint,
                authorized_final_topk_k=authorized_final_topk_k,
            )
