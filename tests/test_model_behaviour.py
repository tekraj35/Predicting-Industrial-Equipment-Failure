"""Behaviour tests: the saved model should react to the documented failure mechanisms
and its top SHAP factors should be the drivers of that mechanism."""
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import recall_score

from pdm.core import FailureModel, from_csv

BASE = dict(type="L", air_temp=298.1, process_temp=308.6, rpm=1551, torque=42.8, tool_wear=0)

CASES = {
    # name: (changes to BASE, expected drivers in the top 3)
    "power too low (PWF)": (dict(type="M", rpm=2800, torque=8, tool_wear=50), {"power", "torque", "rpm"}),
    "power too high (PWF)": (dict(rpm=1300, torque=70, tool_wear=50), {"power", "torque", "rpm"}),
    "heat dissipation (HDF)": (dict(air_temp=302.5, process_temp=310.5, rpm=1300, torque=55, tool_wear=50), {"temp_diff", "rpm", "air_temp", "process_temp"}),
    "overstrain (OSF)": (dict(rpm=1400, torque=55, tool_wear=220), {"wear_torque", "tool_wear", "torque"}),
}
DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def model():
    return FailureModel()


def test_normal_reading_is_low_risk(model):
    row = model.predict(BASE).iloc[0]
    assert row["risk"] == "low" and not row["failure"]


@pytest.mark.parametrize("name", CASES)
def test_failure_mechanism_is_flagged(model, name):
    change, _ = CASES[name]
    row = model.predict({**BASE, **change}).iloc[0]
    assert row["failure"], f"{name}: probability {row['probability']}"


@pytest.mark.parametrize("name", CASES)
def test_top_factors_are_the_drivers(model, name):
    change, drivers = CASES[name]
    top3 = {f["feature"] for f in model.explain({**BASE, **change}, top=3)}
    assert top3 & drivers, f"{name}: top 3 = {top3}"
    top1 = model.explain({**BASE, **change}, top=1)[0]
    assert top1["shap"] > 0 and top1["feature"] in drivers


def test_risk_rises_with_tool_wear_under_load(model):
    probs = [model.predict({**BASE, "rpm": 1400, "torque": 55, "tool_wear": w}).iloc[0]["probability"] for w in (0, 100, 230)]
    assert probs[0] < probs[2] and probs[1] < probs[2]


def test_prediction_is_deterministic(model):
    a = model.predict({**BASE, "torque": 65}).iloc[0]["probability"]
    b = model.predict({**BASE, "torque": 65}).iloc[0]["probability"]
    assert a == b


def test_recall_on_sample_file(model):
    # the 10 failures in the sample file were drawn from the full dataset
    df = from_csv(pd.read_csv(DATA / "sample_readings.csv"))
    full = pd.read_csv(DATA / "sample_labels.csv")
    out = model.predict(df)
    assert recall_score(full["failure"], out["failure"]) >= 0.8
