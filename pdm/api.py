"""FastAPI service that returns the failure probability and the main SHAP factors."""
from typing import List, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pdm.core import FailureModel, rule_check

app = FastAPI(title="Explainable failure prediction API", version="1.0")
model = FailureModel()


class MachineReading(BaseModel):
    type: Literal["L", "M", "H"]
    air_temp: float = Field(..., ge=290, le=310, description="Air temperature [K]")
    process_temp: float = Field(..., ge=300, le=320, description="Process temperature [K]")
    rpm: float = Field(..., ge=1000, le=3000, description="Rotational speed [rpm]")
    torque: float = Field(..., ge=0, le=100, description="Torque [Nm]")
    tool_wear: float = Field(..., ge=0, le=300, description="Tool wear [min]")


class BatchRequest(BaseModel):
    readings: List[MachineReading] = Field(..., min_length=1, max_length=5000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(reading: MachineReading, top: int = 5):
    data = reading.model_dump()
    try:
        row = model.predict(data).iloc[0]
        factors = model.explain(data, top=top)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))
    return {
        "probability": float(row["probability"]),
        "failure": bool(row["failure"]),
        "risk": row["risk"],
        "threshold": round(model.threshold, 2),
        "top_factors": factors,
        "rules_met": [{"mode": m, "rule": r} for m, _, r in rule_check(data)],
    }


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    df = pd.DataFrame([r.model_dump() for r in req.readings])
    out = model.predict(df)
    return {"n": len(out), "n_failures": int(out["failure"].sum()),
            "results": out[["probability", "failure", "risk"]].to_dict(orient="records")}
