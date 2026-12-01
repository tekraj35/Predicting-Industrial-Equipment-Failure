"""Unit tests for feature engineering, input checks and the prediction output."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pdm.core import FailureModel, make_features, risk_level, rule_check, validate

NORMAL = dict(type="L", air_temp=298.1, process_temp=308.6, rpm=1551, torque=42.8, tool_wear=0)
DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def model():
    return FailureModel()


def test_engineered_features_are_correct(model):
    X = make_features(pd.DataFrame([NORMAL]), model.features).iloc[0]
    assert X["temp_diff"] == pytest.approx(10.5)
    assert X["power"] == pytest.approx(42.8 * 1551 * 2 * np.pi / 60)
    assert X["wear_torque"] == 0
    assert (X["type_L"], X["type_M"], X["type_H"]) == (1, 0, 0)


def test_feature_order_matches_training(model):
    X = make_features(pd.DataFrame([NORMAL]), model.features)
    assert list(X.columns) == model.features
    assert list(X.columns) == list(model.model.feature_names_in_)


def test_lower_case_type_is_accepted(model):
    p = model.predict({**NORMAL, "type": "m"})
    assert p["probability"].between(0, 1).all()


@pytest.mark.parametrize("field,value", [("rpm", 5000), ("air_temp", 250), ("torque", -1), ("tool_wear", 400)])
def test_out_of_range_values_are_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        validate(pd.DataFrame([{**NORMAL, field: value}]))


def test_missing_column_is_rejected():
    df = pd.DataFrame([NORMAL]).drop(columns="torque")
    with pytest.raises(ValueError, match="missing columns: torque"):
        validate(df)


def test_unknown_type_is_rejected():
    with pytest.raises(ValueError, match="type"):
        validate(pd.DataFrame([{**NORMAL, "type": "X"}]))


def test_empty_value_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        validate(pd.DataFrame([{**NORMAL, "rpm": None}]))


def test_threshold_loaded_from_json(model):
    assert model.name == "RF"
    assert model.threshold == pytest.approx(0.41)


def test_alarm_agrees_with_threshold(model):
    df = pd.read_csv(DATA / "sample_readings.csv").rename(columns={
        "Type": "type", "Air temperature [K]": "air_temp", "Process temperature [K]": "process_temp",
        "Rotational speed [rpm]": "rpm", "Torque [Nm]": "torque", "Tool wear [min]": "tool_wear"})
    out = model.predict(df)
    assert out["probability"].between(0, 1).all()
    assert (out["failure"] == (out["probability"] >= model.threshold)).all()


def test_shap_values_add_up_to_probability(model):
    sv, X = model.shap_values(pd.DataFrame([NORMAL, {**NORMAL, "torque": 8, "rpm": 2800}]))
    prob = model.model.predict_proba(X)[:, 1]
    assert np.allclose(model.base_value() + sv.sum(axis=1), prob, atol=1e-6)


def test_explain_returns_sorted_factors(model):
    f = model.explain(NORMAL, top=5)
    assert len(f) == 5
    sizes = [abs(x["shap"]) for x in f]
    assert sizes == sorted(sizes, reverse=True)


def test_risk_levels():
    assert risk_level(0.9, 0.41) == "high"
    assert risk_level(0.25, 0.41) == "medium"
    assert risk_level(0.05, 0.41) == "low"


def test_rule_check_normal_reading():
    assert rule_check(NORMAL) == []


def test_rule_check_flags_power_and_overstrain():
    modes = [r[0] for r in rule_check({**NORMAL, "rpm": 1300, "torque": 70, "tool_wear": 180})]
    assert modes == ["PWF", "OSF"]
