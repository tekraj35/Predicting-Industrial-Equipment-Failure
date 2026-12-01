"""Shared code for the API and the dashboard: feature engineering, input checks,
prediction with the saved Random Forest and SHAP explanations."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"

# raw inputs a user gives for one machine reading
RAW_INPUTS = ["type", "air_temp", "process_temp", "rpm", "torque", "tool_wear"]

# accepted range for each numeric input (slightly wider than the AI4I data)
RANGES = {
    "air_temp": (290.0, 310.0),
    "process_temp": (300.0, 320.0),
    "rpm": (1000.0, 3000.0),
    "torque": (0.0, 100.0),
    "tool_wear": (0.0, 300.0),
}
TYPES = ("L", "M", "H")

# overstrain limits of the dataset for each product type
OSF_LIMIT = {"L": 11000, "M": 12000, "H": 13000}

LABELS = {
    "air_temp": "Air temperature [K]",
    "process_temp": "Process temperature [K]",
    "rpm": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "tool_wear": "Tool wear [min]",
    "type_H": "Type H",
    "type_L": "Type L",
    "type_M": "Type M",
    "temp_diff": "Temperature difference [K]",
    "power": "Power [W]",
    "wear_torque": "Tool wear x torque",
}

# column names of the original csv mapped to the names used in the model
CSV_COLUMNS = {
    "Type": "type",
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
}


def validate(df):
    """Raise ValueError if a column is missing or a value is outside its range."""
    missing = [c for c in RAW_INPUTS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    if df[RAW_INPUTS].isna().any().any():
        raise ValueError("input contains empty values")
    bad_type = ~df["type"].astype(str).str.upper().isin(TYPES)
    if bad_type.any():
        raise ValueError("type must be L, M or H")
    for col, (lo, hi) in RANGES.items():
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any():
            raise ValueError(f"{col} must be numeric")
        if ((values < lo) | (values > hi)).any():
            raise ValueError(f"{col} must be between {lo:g} and {hi:g}")


def make_features(df, feature_order):
    """Build the engineered features and one-hot type in the order used in training."""
    X = df.copy()
    X["type"] = X["type"].astype(str).str.upper()
    for col in RANGES:
        X[col] = X[col].astype(float)
    X["temp_diff"] = X["process_temp"] - X["air_temp"]
    X["power"] = X["torque"] * X["rpm"] * 2 * np.pi / 60
    X["wear_torque"] = X["tool_wear"] * X["torque"]
    for t in TYPES:
        X[f"type_{t}"] = (X["type"] == t).astype(int)
    return X[feature_order]


def rule_check(row):
    """Return the documented AI4I failure rules that this reading meets."""
    temp_diff = row["process_temp"] - row["air_temp"]
    power = row["torque"] * row["rpm"] * 2 * np.pi / 60
    strain = row["tool_wear"] * row["torque"]
    t = str(row["type"]).upper()
    rules = []
    if temp_diff < 8.6 and row["rpm"] < 1380:
        rules.append(("HDF", "heat dissipation", f"temperature difference {temp_diff:.1f} K < 8.6 K and speed < 1380 rpm"))
    if power < 3500 or power > 9000:
        rules.append(("PWF", "power", f"power {power:,.0f} W outside 3,500 to 9,000 W"))
    if strain > OSF_LIMIT[t]:
        rules.append(("OSF", "overstrain", f"wear x torque {strain:,.0f} > {OSF_LIMIT[t]:,} for type {t}"))
    if 200 <= row["tool_wear"] <= 240:
        rules.append(("TWF", "tool wear", f"tool wear {row['tool_wear']:.0f} min in the 200 to 240 min replacement window"))
    return rules


def risk_level(prob, threshold):
    if prob >= threshold:
        return "high"
    if prob >= threshold / 2:
        return "medium"
    return "low"


class FailureModel:
    """Loads the saved model and its threshold, and returns predictions with SHAP factors."""

    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        self.model = joblib.load(model_dir / "final_model.joblib")
        info = json.loads((model_dir / "final_model_info.json").read_text())
        self.name = info["model"]
        self.features = info["features"]
        self.threshold = float(info["threshold"])
        self.params = info.get("params", {})
        self.explainer = shap.TreeExplainer(self.model)

    def _frame(self, data):
        df = pd.DataFrame([data]) if isinstance(data, dict) else data.reset_index(drop=True)
        validate(df)
        return df, make_features(df, self.features)

    def predict(self, data):
        """Probability of failure, alarm flag and risk level for each row."""
        df, X = self._frame(data)
        prob = self.model.predict_proba(X)[:, 1]
        out = df[RAW_INPUTS].copy()
        out["probability"] = prob.round(4)
        out["failure"] = prob >= self.threshold
        out["risk"] = [risk_level(p, self.threshold) for p in prob]
        return out

    def shap_values(self, data):
        """SHAP values of the failure class, one row per reading."""
        _, X = self._frame(data)
        sv = self.explainer.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        return pd.DataFrame(sv, columns=self.features), X

    def base_value(self):
        ev = np.atleast_1d(self.explainer.expected_value)
        return float(ev[1] if ev.size > 1 else ev[0])

    def explain(self, data, top=5):
        """Top SHAP factors of a single reading, largest absolute effect first."""
        sv, X = self.shap_values(data)
        row = sv.iloc[0]
        order = row.abs().sort_values(ascending=False).index[:top]
        return [
            {
                "feature": f,
                "label": LABELS[f],
                "value": round(float(X.iloc[0][f]), 2),
                "shap": round(float(row[f]), 4),
                "effect": "raises risk" if row[f] > 0 else "lowers risk",
            }
            for f in order
        ]


def from_csv(df):
    """Accept either the original AI4I column names or the short names."""
    return df.rename(columns=CSV_COLUMNS)
