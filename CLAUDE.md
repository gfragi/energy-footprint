# energy-footprint

Measures the energy and carbon footprint of model inference with CodeCarbon: a core measurement method,
adapters (Python callables, tabular ONNX, OpenAI-compatible LLM endpoints) and the `energy-footprint` CLI.
Usage: `README.md`. Internals: `docs/ARCHITECTURE.md`. Design history: `docs/sdlc/`.

The AISC plugin lives in its own repo, `gfragi/aisc-plugin-energy`, and depends on this package by Git tag.

## Commands

- `uv sync --dev`
- `uv run pytest`
- `uv run ruff check . && uv run ruff format --check .`
- `uv run energy-footprint measure examples/sklearn_batch_sizes.py:variants --contention-threshold 30`

## Conventions

- Heavy imports (numpy, pandas, onnxruntime, codecarbon, requests) go inside functions.
- Nothing here imports `aisc_plugin_interface`; AISC code belongs in the plugin repo.
- Measure names, units, dimensions, report files and event keys are a public contract with the AISC
  plugin and its users: do not change them without saying so, and release a new tag when they change.
- Never weaken or delete an existing test to make a change pass.
- No partner-confidential details in code, docs or commits (public repo).

## Things Claude gets wrong

(Add an entry when the same mistake happens twice.)
