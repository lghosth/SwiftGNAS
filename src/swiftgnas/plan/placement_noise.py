from __future__ import annotations
import hashlib
import json
import math
import random

CV_LEVELS = (0.0, 0.2, 0.4, 0.8, 1.6)


def noise_contract(cv, seed):
    if cv is None:
        if seed is not None:
            raise ValueError("placement noise seed requires an explicit CV")
        return None
    if type(cv) not in (int, float) or not math.isfinite(cv) or cv not in CV_LEVELS:
        raise ValueError(f"placement noise CV must be one of {CV_LEVELS}")
    if type(seed) is not int or seed < 0:
        raise ValueError("placement noise requires an independent nonnegative integer seed")
    return {"schema": "lognormal_group_placement_v1", "cv_hex": float(cv).hex(), "seed": seed}


def group_factor(task, cv, seed):
    contract = noise_contract(cv, seed)
    if contract is None:
        return (1.0, None)
    group = {
        "round_id": task.round_id,
        "phase": task.phase,
        "prefix": task.prefix_fingerprint,
        "chunk_ordinal": task.chunk_ordinal,
        "members": list(task.ordered_proposal_ids),
    }
    key = hashlib.sha256(json.dumps(group, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if cv == 0:
        return (1.0, key)
    derived = hashlib.sha256(f"lognormal_group_placement_v1:{seed}:{key}".encode()).digest()
    z = random.Random(int.from_bytes(derived, "big")).gauss(0.0, 1.0)
    sigma = math.sqrt(math.log1p(float(cv) ** 2))
    factor = math.exp(sigma * z - sigma * sigma / 2)
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("invalid placement noise factor; no clipping/fallback")
    return (factor, key)
