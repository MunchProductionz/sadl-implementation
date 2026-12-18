# Project guidance

- Keep the project focused on understanding and testing SADL with small, seeded synthetic tensors. Use the [paper](https://arxiv.org/abs/2611.21596) and [reference implementation](https://github.com/zju3dv/SADL) to check the math and gradient behavior. Record deliberate simplifications in `docs/`.
- Implement the loss in plain PyTorch so it can be tested directly, and use PyTorch Lightning to run training. Keep examples small enough to run on a CPU.
- Use descriptive variable and function names, explicit loops in place of list and dict comprehensions, and vectorized PyTorch operations for tensor math. Give each module a top-level docstring and each function a one-line docstring. Omit inline and block comments.
- Type function signatures. Use Pydantic models for validated configuration and typed models such as dataclasses for structured inputs and outputs. Keep simple values and tensors as plain typed arguments where they suffice.
- Keep all defaults in `configs/base.yaml`. Recursively overlay values from one file in `configs/experiment/` and validate the result with Pydantic. Each experiment file should contain only the values it changes.
- Manage dependencies with uv and run Python commands with `uv run`. When changing the loss, verify its output and gradients on small, deterministic inputs.
