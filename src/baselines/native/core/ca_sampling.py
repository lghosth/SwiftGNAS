from __future__ import annotations

LEGACY = "step_first_batch_v1"
TRAVERSAL = "epoch_traversal_v1"
COUNTERS = ("exposure_sync_steps", "exposure_epochs", "exposure_worker_epochs", "exposure_tail_noops")


def parse_sampling_protocol(config):
    value = (config or {}).get("sampling_protocol", LEGACY)
    if value not in (LEGACY, TRAVERSAL):
        raise ValueError(f"unknown CA sampling_protocol: {value!r}")
    return value


def positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def validate_traversal_training(epochs, batch_size, steps_per_epoch):
    positive_int(epochs, "epochs")
    positive_int(batch_size, "batch_size")
    if steps_per_epoch is not None:
        raise ValueError("epoch_traversal_v1 requires steps_per_epoch=None; fixed-step truncation is forbidden")


def traversal_workload(counts, epochs, batch_size):
    validate_traversal_training(epochs, batch_size, None)
    counts = list(counts)
    if not counts:
        raise ValueError("epoch_traversal_v1 requires nonempty partitions")
    for count in counts:
        positive_int(count, "partition train seeds (empty partitions forbidden)")
    batches = [(n + batch_size - 1) // batch_size for n in counts]
    sync = epochs * max(batches)
    updates = epochs * sum(batches)
    return {
        "partition_train_nodes": counts,
        "partition_batches_per_epoch": batches,
        "epochs": epochs,
        "sync_steps": sync,
        "local_updates": updates,
        "seed_exposures": epochs * sum(counts),
        "worker_epochs": epochs * len(counts),
        "tail_noops": sync * len(counts) - updates,
    }
