# Supply and Demand Loss (SADL)

A small project for understanding and testing the SADL loss on synthetic data. It focuses on the loss computation and its gradients. Reproducing the paper's benchmarks is outside the scope of this project.

[Research paper](https://arxiv.org/abs/2611.21596) · [Authors' PyTorch implementation](https://github.com/zju3dv/SADL)

## Setup

Install uv and run this from the repository root. The project supports Python 3.12 and 3.13.

```sh
uv sync --locked
```

Run the one-epoch CPU experiment and the focused tests.

```sh
uv run python scripts/train.py --experiment smoke
uv run python -m unittest discover -s tests
```

Omit `--experiment smoke` to use the base config. The script prints the final epoch's losses and capacities.

## Layout

| Path | Purpose |
| --- | --- |
| `src/sadl/config/` | Typed config models and YAML loading |
| `src/sadl/loss/` | PyTorch loss and capacity calculations |
| `src/sadl/training/` | Synthetic data and Lightning training |
| `configs/base.yaml` | Defaults for all experiments |
| `configs/experiment/` | Overrides for individual experiments |
| `data/` | Local data artifacts, if needed. The demo generates dummy data in memory. |
| `docs/` | Notes connecting the equations to the implementation |
| `scripts/` | Runnable experiment entry points |

The config loader recursively overlays one experiment YAML on `configs/base.yaml`, then validates the merged values with Pydantic. For example, `smoke.yaml` reduces the sample count and epoch count while inheriting the base batch size and learning rate.

See [How SADL works](docs/context/sadl.md) for the formulas and gradient paths.
