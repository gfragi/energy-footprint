import numpy as np
import pandas as pd
import pytest

from energy_footprint.adapters.onnx_tabular import batch_slices
from energy_footprint.core.carbon import IntensitySource, resolve_intensity
from energy_footprint.core.measure import background_cpu_pct
from energy_footprint.core.quality import TaskType, compute_quality, infer_task


def test_intensity_precedence(monkeypatch):
    calls = []

    def fake_fetch(token, zone):
        calls.append((token, zone))
        return 42.0

    monkeypatch.setattr("energy_footprint.core.carbon.fetch_live_intensity", fake_fetch)

    assert resolve_intensity(150.0, "tok", "LU").source == IntensitySource.USER
    assert calls == []

    live = resolve_intensity(None, "tok", "LU")
    assert live.source == IntensitySource.ELECTRICITY_MAPS_LIVE and live.forced_g_per_kwh == 42.0

    assert resolve_intensity(None, "tok", None).source == IntensitySource.COUNTRY_AVERAGE
    assert resolve_intensity(None, None, "LU").source == IntensitySource.COUNTRY_AVERAGE


def test_intensity_falls_back_when_offline(monkeypatch):
    monkeypatch.setattr("energy_footprint.core.carbon.fetch_live_intensity", lambda token, zone: None)
    resolved = resolve_intensity(None, "tok", "LU")
    assert resolved.source == IntensitySource.COUNTRY_AVERAGE and resolved.forced_g_per_kwh is None


def test_background_cpu_pct():
    # 4 cores for 10 s = 40 CPU-seconds of capacity; this process used 10 (25%), the machine 30 (75%)
    process_pct, background_pct = background_cpu_pct(10, 30, 40, elapsed_s=10, cpu_count=4)
    assert process_pct == pytest.approx(25.0)
    assert background_pct == pytest.approx(50.0)
    # Sampling jitter can put the process slightly above the machine; never report negative load
    assert background_cpu_pct(10, 9, 40, elapsed_s=10, cpu_count=4)[1] == 0.0


def test_batch_slices():
    assert batch_slices(10, 0) == [slice(0, 10)]
    assert batch_slices(10, 4) == [slice(0, 4), slice(4, 8), slice(8, 10)]


def test_task_inference():
    assert infer_task(np.array([0, 1, 1])) == TaskType.CLASSIFICATION
    assert infer_task(np.array([0.0, 1.0, 1.0])) == TaskType.CLASSIFICATION
    assert infer_task(np.array([0.5, 1.2, 3.3])) == TaskType.REGRESSION


def test_quality_handles_probabilities_and_strings():
    proba = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert compute_quality(np.array([0, 1]), proba, TaskType.AUTO).score == 1.0
    assert compute_quality(np.array(["a", "b"]), np.array(["a", "a"]), TaskType.AUTO).score == 0.5


def test_feeds_per_column_inputs():
    from energy_footprint.adapters.onnx_tabular import build_feeds

    class Node:
        def __init__(self, name, type_):
            self.name, self.type, self.shape = name, type_, [None, 1]

    class Session:
        def get_inputs(self):
            return [Node("capital_gain", "tensor(float)"), Node("city", "tensor(string)")]

    feeds = build_feeds(Session(), pd.DataFrame({"capital-gain": [1, 2], "city": ["a", "b"]}))
    assert feeds["capital_gain"].dtype == np.float32 and feeds["capital_gain"].shape == (2, 1)
    assert feeds["city"].dtype == object


def test_units_avoid_aisc_percent_heuristic():
    # The AISC KPI card multiplies "%" scores <= 1 by 100 (treating them as fractions), so a
    # value of -25.3 would show as -2530%. Percentages must use the "percent" unit instead.
    from energy_footprint.core.measures import METRICS

    # Except fractions between 0 and 1, which the card shows as a coloured percentage on purpose
    fractions = {"Reliable Measurements"}
    assert not [name for name, (unit, _, _) in METRICS.items() if "%" in unit and name not in fractions]
