# Supply and Demand Loss (SADL)

A small project for understanding and testing the SADL loss on synthetic data. It focuses on the loss computation and its gradients. Reproducing the paper's benchmarks is outside the scope of this project.

[Research paper](https://arxiv.org/abs/2611.21596) · [Authors' PyTorch implementation](https://github.com/zju3dv/SADL)

## Setup

Install uv and run this from the repository root. The project supports Python 3.12 and 3.13.

```sh
uv sync --locked
```

The scaffold includes dependencies and YAML examples. The loss, config loader, and training script are still to be implemented.

## Layout

| Path | Purpose |
| --- | --- |
| `src/sadl/` | PyTorch loss, typed config models, and Lightning training code |
| `configs/base.yaml` | Defaults for all experiments |
| `configs/experiment/` | Overrides for individual experiments |
| `data/` | Local data artifacts, if needed. Dummy data will be generated in memory. |
| `docs/` | Notes connecting the equations to the implementation |
| `scripts/` | Runnable experiment entry points |

The config loader will recursively overlay one experiment YAML on `configs/base.yaml`, then validate the merged values with Pydantic. For example, `smoke.yaml` reduces the sample count and epoch count while inheriting the base batch size and learning rate.
