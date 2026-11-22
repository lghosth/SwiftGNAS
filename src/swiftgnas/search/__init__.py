from collections.abc import Mapping
from typing import Any
from swiftgnas.search.candidate import Candidate, PrefixSpec, Profile
from swiftgnas.search.probe import generate_candidates


def candidates_from_proposals(
    proposals: list,
    *,
    registry: object,
    graph_stats: object,
    input_dim: int,
    strategy: str = "static_khop",
    prefix_depth: int = 1,
    round_id: int = 0,
    cohort_id: int = 0,
    worker_id: int = 0,
    arm: str = "controller",
    planned_slots: Mapping[str, int] | None = None,
    bank_entries: Mapping[int, Any] | None = None,
    policy_seed: int | None = None,
    model_seed: int | None = None,
    data_seed: int | None = None,
    calibration: Any | None = None,
) -> list[Candidate]:
    from swiftgnas.search.probe import _candidate_from_dag

    results: list[Candidate] = []
    for proposal in proposals:
        dag = proposal.dag
        metadata = dict(getattr(proposal, "metadata", {}) or {})
        metadata.setdefault("round_id", round_id)
        metadata.setdefault("cohort_id", cohort_id)
        metadata.setdefault("worker_id", worker_id)
        if planned_slots is not None:
            metadata["planned_slot"] = int(planned_slots[proposal.proposal_id])
        if policy_seed is not None:
            metadata["policy_seed"] = int(policy_seed)
        if model_seed is not None:
            metadata["model_seed"] = int(model_seed)
        if data_seed is not None:
            metadata["data_seed"] = int(data_seed)
        candidate = _candidate_from_dag(
            dag,
            proposal_id=proposal.proposal_id,
            round_id=int(metadata.get("round_id", round_id)),
            cohort_id=int(metadata.get("cohort_id", cohort_id)),
            worker_id=int(metadata.get("worker_id", worker_id)),
            arm=arm,
            prefix_depth=prefix_depth,
            graph_stats=graph_stats,
            input_dim=input_dim,
            strategy=strategy,
            calibration=calibration,
            registry=registry,
            proposal_metadata=metadata,
        )
        if candidate is not None:
            if bank_entries is not None:
                bank_idx = int(metadata.get("bank_idx", -1))
                if bank_idx not in bank_entries:
                    raise ValueError(f"proposal {proposal.proposal_id} has no selected canonical bank entry")
                expected = bank_entries[bank_idx]
                expected_fp = str(getattr(expected, "runtime_prefix_fingerprint", ""))
                if not expected_fp:
                    expected_fp = str(getattr(expected, "prefix_fingerprint", ""))
                if candidate.prefix.fingerprint != expected_fp:
                    raise ValueError(
                        f"candidate {proposal.proposal_id} PrefixSpec.fingerprint does not match selected bank entry"
                    )
            results.append(candidate)
    return results


__all__ = ["Candidate", "PrefixSpec", "Profile", "candidates_from_proposals", "generate_candidates"]
