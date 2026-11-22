# SwiftGNAS: Accelerating and Scaling Multi-GPU Graph Neural Architecture Search via Prefix Reuse

SwiftGNAS accelerates graph neural architecture search through computation sharing. Across five graph datasets, the paper reports **6.22× average speedup and up to 8.14× speedup** in total training time relative to the fastest baseline on each dataset. SwiftGNAS training time includes reference and final training but excludes evaluation. The Reddit and Products comparisons use extrapolated baseline times.

## Structure

- `src/swiftgnas/`: SwiftGNAS system and required runtime code.
- `src/baselines/`: AP, FastGNAS, CA and PipeGCN implementations.
- `configs/`: system configurations, dataset recipes and search space.
- `pyproject.toml`, `uv.lock`, `.python-version`: uv deployment files.

## Setup

```bash
uv sync --frozen --no-dev
```

## Run

```bash
uv run swiftgnas --help
uv run swiftgnas --config configs/swiftgnas.yaml --dataset-root ./dataset --output ./outputs/swiftgnas
uv run swiftgnas-baseline ap --config configs/baselines/ap.yaml --dataset-root ./dataset --output ./outputs/ap
```

For the eight-GPU Coauthor CS configuration with frozen-boundary suffix execution:

```bash
uv run swiftgnas --config configs/swiftgnas-shared.yaml --dataset-root ./dataset --output ./outputs/swiftgnas-shared
```

Add `--check-config` to inspect the effective configuration without training.
