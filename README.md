# energy-footprint

Measure how much energy a model uses to make predictions, and how much CO2 that energy causes.

You describe the variants to compare (batch sizes, precisions, models, ...). `energy-footprint` runs each
one repeatedly while [CodeCarbon](https://codecarbon.io) tracks energy, then reports:

- energy and CO2 emissions, total and per unit of work (per inference, per token, per search, ...)
- latency, throughput, power draw and CPU utilization
- quality metrics you choose (accuracy, R², or your own), so energy can be weighed against quality
- which variant uses the least energy, and whether background load made a measurement unreliable

Every result says whether the energy was **measured** by hardware counters or **estimated**, and where the
**carbon intensity** came from.

It is a library with a command line:

- `energy_footprint.core`: the measurement method (idle baseline, timed passes, contention check, reports).
- `energy_footprint.adapters`: turn a kind of model into workloads: any Python callable, tabular ONNX
  (FP32 vs dynamically quantized INT8), or an LLM behind an OpenAI-compatible endpoint.
- `energy-footprint measure`: the CLI.

The [AISC](https://github.com/lux-ai-factory) evaluation plugin built on it lives in
[aisc-plugin-energy](https://github.com/gfragi/aisc-plugin-energy). Based on the thesis prototype
[energy-aware-logging-mechanism](https://github.com/neokol/energy-aware-logging-mechanism). For how it works
inside, see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). There is no PyPI release yet; install a tagged
version from Git:

```bash
uv add "energy-footprint @ git+https://github.com/gfragi/energy-footprint@v0.1.0"
```

Or work from a clone:

```bash
uv sync --dev
uv run energy-footprint measure examples/sklearn_batch_sizes.py:variants --contention-threshold 30
```

## Measure any Python model

For models that aren't ONNX, or that can't leave your machine (scikit-learn, TabPFN, an SDK, a
request to a served model), write a function that returns the variants to compare, and run the CLI.
It writes three report files (`energy_summary.csv`, `energy_report.json`, `results_interpretation.md`)
plus `measures.json`, every measure with its unit and direction. Only the reports need to be shared, not
the model or the data.

```python
# my_variants.py
from energy_footprint.adapters.callable import CallableVariant


def variants():
    model, X = load_my_model_and_test_data()
    return [
        CallableVariant("batch=1", model.predict, X, batch_size=1),
        CallableVariant("batch=64", model.predict, X, batch_size=64),
    ]
```

```bash
uv run energy-footprint measure my_variants.py:variants --seconds 30 --out reports/
uv run energy-footprint measure examples/sklearn_batch_sizes.py:variants   # a ready-made example
```

- **Variants** can differ in anything: batch size, model, precision, gallery size. The report compares
  each with the first and names the one with the lowest energy.
- **Units**: one unit is one item of `data` by default ("inference"). For other work, set `unit` and
  `count`, e.g. `CallableVariant("1:N", search, probes, unit="search")`. The report then says "per
  search". The CSV and JSON keep their usual keys (`energy_uj_per_inference` means "per unit"), and the
  JSON adds `"unit": "search"`.
- **Not measured**: building each variant, its optional `prepare` hook, and the warm-up passes.
- **Options**: `--seconds`, `--repetitions`, `--warmup`, `--contention-threshold` (use 20-30 on a busy
  desktop), `--country`, `--intensity`, `--pue`, `--cpu-power`, `--out`. Live carbon intensity is used
  when `ELECTRICITY_MAPS_API_TOKEN` and `ELECTRICITY_MAPS_ZONE` are set.
- **Very fast functions**: the harness's own work, timing each call, is about 0.3 µs per call on a
  laptop. For a function that takes about 1 µs or less, that overhead is a large share of the measured
  energy. Give each call more work, e.g. a larger `batch_size`.

### Quality metrics

To weigh energy against quality, return a `Comparison` with the metrics to score each variant with.
Metrics run after measuring, so they don't count towards energy.

```python
from energy_footprint.core import Accuracy, Comparison, MetricFunction


def variants():
    model, X, y = load_my_model_and_test_data()
    return Comparison(
        [CallableVariant(f"batch={n}", model.predict, X, batch_size=n) for n in (1, 64)],
        quality=[
            Accuracy(y),  # built in, like R2(y); uses workload.predict()
            MetricFunction("FNMR@FMR=1e-4", my_fnmr, higher_is_better=False, negligible=0.001),
        ],
    )
```

- **Your own metric**: `MetricFunction(name, fn)`, where `fn(workload)` returns a number.
  `workload.predict()` runs the variant's function over all its data, or your code can do its own
  evaluation. Any object with `name` and `score(workload)` works too.
- **Direction and tolerance**: `higher_is_better=False` for error rates such as FNMR. `negligible` is the
  change too small to matter (default 0.01, right for accuracy). The verdicts use both: for FNMR, an
  increase counts as a drop in quality.
- **Several metrics**: the first is the primary one. It fills `quality_metric` / `quality_score` and
  drives the comparison. Each metric appears under its own name in `measures.json`, the extra
  `quality_2_*` CSV columns, the JSON `qualities` list, and the report's "Quality metrics" table.
- **Failures**: a metric that throws is logged and left out of that variant, and the report says so.
  The energy results are kept.

The target file is imported and run like `python my_variants.py`, so only point the CLI at code you trust.

## Carbon intensity

Emissions = energy × the carbon intensity of your electricity. The first source available is used:

1. **Your value**: `--intensity 250` (gCO2eq/kWh). Look up your region on
   [Electricity Maps](https://app.electricitymaps.com), or ENTSO-E / EEA for the EU.
2. **Live data**: set `ELECTRICITY_MAPS_API_TOKEN` and `ELECTRICITY_MAPS_ZONE` (e.g. `LU`, `GR`, `DE`). If
   the lookup fails, it falls back to option 3.
3. **Country average**: CodeCarbon's yearly average for `--country` (ISO 3-letter code, default `LUX`).
   Works offline.

`--pue` adds data-centre overhead (default 1.0).

## Measured vs estimated energy

What can be measured depends on the machine:

| Machine | Result (`measurement_mode`) |
|---|---|
| Linux, Intel/AMD CPU, RAPL readable | `measured-rapl` |
| Linux + NVIDIA GPU | GPU energy measured too |
| macOS, Windows, containers without RAPL | `estimated-tdp`: CPU load × rated CPU power; pass `--cpu-power` with your chip's real wattage for `estimated-user-power` |

Estimates still compare variants fairly, because all are estimated the same way. Treat the absolute kWh
figures as approximate. Even `measured-rapl` covers only the CPU package: CodeCarbon reads RAPL without the
DRAM domain and models RAM from its size. Disk, network, fans and power-supply losses are not counted.

### Gross and above-idle energy

Every run is measured with CodeCarbon in *machine* mode: the CPU package (RAPL counters, or TDP × the
machine's load) plus RAM. Before measuring, it reads the idle machine for `--idle-baseline` seconds (default 10). Every
figure is then reported two ways:

- **above idle** (*Energy Consumed*, *Energy per Inference*/*Token*, *CO2 Emissions*, *CPU/RAM/GPU Energy*,
  *Energy Savings vs FP32*): gross minus idle power over the same time, per component, never below 0. This
  is the figure to compare models with.
- **gross** (*Gross Energy Consumed*, *Gross Energy per Inference*/*Token*, *Average Power*): what CodeCarbon
  read, idle draw included.

So the boundary is the same with and without RAPL, and the savings no longer depend on the host. RAM above
idle is usually about 0, because CodeCarbon models it as constant.

When the idle reading is as high as the run's own (usually other work ran while idle was read, or the run
was very short), the energy above idle can't be told apart from noise. That variant is then marked
unreliable (`contention = true`, `reliable: false`), and the report says why. Re-run with nothing else
running, a longer `--idle-baseline` and a longer `--seconds`.

## Development

```bash
uv sync --dev
uv run pytest            # tests generate their own sample models
uv run ruff check . && uv run ruff format --check .
```

The OpenAI-compatible adapter's tests run against a local fake endpoint, which you can also start by hand:
`uv run python scripts/fake_openai_server.py --port 8099` (then use `http://127.0.0.1:8099/v1`).

Keep heavy imports (numpy, pandas, onnxruntime, codecarbon, requests) **inside functions**: front-ends such
as the AISC plugin import this package to build forms before its dependencies are installed.

Releases are Git tags (`v0.1.0`, ...). The AISC plugin pins one, so bump `version` in `pyproject.toml`, tag,
and push the tag before pointing the plugin at it.
