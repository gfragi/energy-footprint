# Architecture: energy-footprint

`energy-footprint` measures how much energy a model uses to do its work, and how much CO2 that energy
causes. It has three layers:

- **core** (`energy_footprint.core`): *how we measure*. Any `Workload` is measured the same way: idle
  baseline, warm-up, timed passes under a CodeCarbon tracker, a contention check, quality scored outside
  the measured part, and the reports. No model library and no AISC code is imported here.
- **adapters** (`energy_footprint.adapters`): *what we measure*. An adapter turns a kind of model into
  `Variant`s that build workloads: any Python callable, a tabular ONNX model (FP32 and its dynamically
  quantized INT8 copy), or an LLM behind an OpenAI-compatible endpoint.
- **front-ends**: *where it runs*. The `energy-footprint` CLI lives here. The AISC evaluation plugin lives in
  its own repository, [aisc-plugin-energy](https://github.com/gfragi/aisc-plugin-energy), and uses this
  package through the same public API.

It builds on the thesis prototype
[energy-aware-logging-mechanism](https://github.com/neokol/energy-aware-logging-mechanism) (CodeCarbon around
ONNX inference, FP32 vs INT8). The design history, step by step, is in `docs/sdlc/`.

## 1. Measuring a variant

`core.run.measure_variants()` builds, measures and scores each variant in turn:

1. **Idle baseline.** Before the first variant, the idle machine is read for a few seconds (CPU and RAM
   power, machine CPU use). Every energy figure is then reported gross and above idle.
2. **Build.** `variant.build()` returns a `Workload` (`unit`, `prepare()`, `batches()`, `run(batch)` returning
   the units done). Building is not measured.
3. **Warm-up passes** run first and are not measured.
4. **Measure.** A CodeCarbon tracker (machine mode) is started. Passes over the workload repeat until both
   the minimum number of passes and the minimum time are reached; each batch is timed for latency. The
   tracker is stopped and its energy (CPU, RAM, GPU), emissions and hardware info are recorded, with how
   they were obtained (section 2).
5. **Contention.** The whole machine's CPU use over the same window is compared with the process's own. If
   other work used more than the contention threshold, or the idle reading was as high as the run's, the
   variant is marked unreliable (`contention = true`) and every affected figure carries an error.
6. **Quality.** The quality metrics (`Accuracy`, `R2`, `MetricFunction`, or any object with `name` and
   `score(workload)`) run after measuring, so they don't count towards energy.

`core.report` then writes `energy_summary.csv`, `energy_report.json` and `results_interpretation.md`
(comparison with the first variant, the lowest-energy variant, verdicts that weigh energy against
quality), and `core.measures.measure_rows()` turns a run into measures with name, unit, direction and
dimensions. For work that can't be measured locally (a remote LLM), `core.estimate` times the passes
without a tracker and labels the energy `estimated-per-<unit>` with its basis.

Batch latencies: the exact count and total are always kept, and at most 100,000 individual latencies (a
fixed-seed random sample past that), so very fast workloads don't produce huge reports. Mean latency and
throughput use the exact totals; P95 is estimated from the sample when there is one.

## 2. Measured or estimated?

CodeCarbon reads real energy counters when it can, and otherwise estimates energy from CPU load and the
CPU's rated power (TDP).

```mermaid
flowchart TD
    start([Tracker starts]) --> rapl{"RAPL counters readable?<br/>/sys/class/powercap"}
    rapl -- yes --> measured["measured-rapl"]
    rapl -- no --> forced{"CPU wattage given?"}
    forced -- yes --> user["estimated-user-power<br/>CPU load × your wattage"]
    forced -- no --> tdp["estimated-tdp<br/>CPU load × rated TDP"]
    start --> gpu{"NVIDIA GPU visible?"}
    gpu -- yes --> nvml["GPU energy measured (NVML)"]
```

- A given CPU wattage is **ignored when RAPL is readable**, because forcing a wattage would turn off the real
  counter in CodeCarbon.
- Estimates still give meaningful **comparisons between variants**, since all are estimated the same way.
  The absolute kWh figures are less certain.
- Containers hide RAPL by default (Docker masks `/sys/devices/virtual/powercap`), so a run in a container
  is usually `estimated-tdp` unless the host exposes the counters.

## 3. Carbon intensity

Emissions = energy × carbon intensity (gCO2eq per kWh). `core.carbon.resolve_intensity()` uses the first
source available: a value given by the user (`user`), a live Electricity Maps lookup when a token and zone
are set (`electricity-maps-live`, 5 s timeout, falls back on failure), or CodeCarbon's yearly country
average (`country-average`, works offline). The live lookup is done here, not by CodeCarbon, so
`intensity_source` always shows the source that was actually used.

## 4. Monitoring events

`core.export.build_events()` turns a run into one event per variant (its own `started_at` / `ended_at`,
metrics, `reliable`), and `send_events()` POSTs them with an optional `X-Api-Key` header. Sending never
raises: failures are returned, and the key is never logged or returned.

## 5. Code map

```
src/energy_footprint/
├── core/                    how we measure: no ONNX or AISC imports (enforced by tests/test_core_boundary.py)
│   ├── measure.py           Workload protocol; PassRunner (warm-up, timed passes); CodeCarbon tracker, mode and
│   │                        contention; idle_baseline() for work in another process
│   ├── estimate.py          estimate(): timed passes without a tracker, energy from a model; llm_energy_wh()
│   │                        (EcoLogits); results labelled estimated-per-<unit> with their basis
│   ├── result.py            MeasurementResult, VariantOutput, EvaluationOutput, unit constants
│   ├── carbon.py            carbon intensity resolution, Electricity Maps lookup, country average without a tracker
│   ├── quality.py           QualityMetric protocol; Accuracy, R2, TaskQuality, MetricFunction; QualityResult
│   ├── export.py            monitoring events (one per variant) and send_events(): POST with X-Api-Key, never raises
│   ├── measures.py          METRICS and measure_rows(): the measures as rows (one "Model Quality", or each
│   │                        metric by name), contention errors, Reliable Measurements;
│   │                        PER_UNIT_METRICS and per_unit_measure_rows() for per-token / per-request runs
│   ├── run.py               measure_variants(): build, measure and score each variant in turn; Comparison
│   └── report.py            energy_summary.csv, energy_report.json, results_interpretation.md (INT8 verdict,
│                            comparison of any variants, unit wording)
├── adapters/                what we measure: model libraries inside functions only, no AISC (same test)
│   ├── onnx_tabular.py      DataFrame → ONNX feeds, batching, OnnxModel and its INT8 copy,
│   │                        OnnxWorkload (one unit = one predicted row), OnnxVariant ("fp32", "int8")
│   ├── callable.py          any Python function as a workload: CallableVariant(name, fn, data, ...)
│   └── openai_chat.py       an LLM behind an OpenAI-compatible endpoint: one request per prompt, output tokens
│                            from `usage`; {{column}} prompt templates, built-in prompts, model-size guess
└── frontends/
    └── cli.py               `energy-footprint measure file.py:variants`: writes the three reports and measures.json
examples/
└── sklearn_batch_sizes.py   a scikit-learn model at three batch sizes, with Accuracy and a custom metric
scripts/
├── make_sample_data.py      sample MLP models (classification, regression) + held-out CSVs
└── fake_openai_server.py    a local OpenAI-compatible endpoint for tests and demos
```

**Import rule:** numpy, pandas, onnxruntime, CodeCarbon and requests are imported **inside functions**,
never at module level, in `core/` and `adapters/` (`tests/test_core_boundary.py` checks this). Front-ends
such as the AISC plugin import the package to build their forms before these libraries are installed.

`energy_footprint.core` exports the function `measure`, which hides the submodule of the same name from
`from energy_footprint.core import measure` and `import energy_footprint.core.measure as x`. Use
`from energy_footprint.core.measure import ...` for the module's other names.

## 6. Limitations

- **Tabular ONNX only** in the ONNX adapter. Image or text models (4-D tensors, tokenizers) need the callable
  adapter.
- **CPU-focused.** GPU energy is only counted if CodeCarbon sees an NVIDIA GPU.
- **Contention is detected, not prevented.** Other work on the machine can't be stopped, only flagged.
- **RAM is modelled, not measured.** CodeCarbon reads RAPL without the DRAM domain and models RAM from its
  size, so RAM above idle is usually about 0.
- **Dynamic INT8 is not always faster.** For small models the per-call activation quantization can cost more
  than it saves (seen on Apple Silicon: INT8 used about 2× the energy of FP32).
