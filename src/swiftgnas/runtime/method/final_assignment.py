from collections.abc import Sequence
from typing import Any


def equal_count_quota(k: int, worker_count: int) -> int:
    if type(k) is not int or type(worker_count) is not int or k < 1 or (worker_count < 1):
        raise ValueError("equal_count_lpt_v1 requires positive integer K and worker_count")
    if k < worker_count or k % worker_count:
        raise ValueError("equal_count_lpt_v1 requires K >= worker_count and exact divisibility")
    return k // worker_count


def equal_count_assignments(tasks: Sequence[Any], *, k: int, worker_count: int) -> dict[int, list[Any]]:
    quota = equal_count_quota(k, worker_count)
    if len(tasks) != k or len({task.proposal_id for task in tasks}) != k:
        raise ValueError("equal_count_lpt_v1 requires exactly K unique selected tasks")
    assignments: dict[int, list[Any]] = {i: [] for i in range(worker_count)}
    loads = [0.0] * worker_count
    for task in sorted(tasks, key=lambda item: (-item.estimated_cost, item.proposal_id)):
        worker = min((i for i in range(worker_count) if len(assignments[i]) < quota), key=lambda i: (loads[i], i))
        assignments[worker].append(task)
        loads[worker] += float(task.estimated_cost)
    if any((len(rows) != quota for rows in assignments.values())):
        raise ValueError("equal_count_lpt_v1 produced unequal assignments")
    return assignments
