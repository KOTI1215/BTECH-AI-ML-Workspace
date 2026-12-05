import io
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = BASE_DIR / "model.joblib"

bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
FEATURES: list[str] = bundle["features"]
FEATURE_META: dict = bundle["feature_meta"]
METRICS: dict = bundle["metrics"]

app = FastAPI(title="CellMorphix Clinical Risk Triage API", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SamplePayload(BaseModel):
    values: dict[str, float]
    sweep_feature: str = "mean radius"


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/metadata")
def get_metadata():
    return {"features": FEATURES, "feature_meta": FEATURE_META, "metrics": METRICS}


@app.post("/api/predict")
def predict_sample(payload: SamplePayload):
    row = {f: float(payload.values.get(f, FEATURE_META[f]["mean"])) for f in FEATURES}
    df = pd.DataFrame([row])[FEATURES]
    pred = int(pipeline.predict(df)[0])
    probs = pipeline.predict_proba(df)[0]
    malignant_prob = float(probs[0])
    benign_prob = float(probs[1])

    target = payload.sweep_feature if payload.sweep_feature in FEATURES else FEATURES[0]
    sweep_vals = np.linspace(FEATURE_META[target]["min"], FEATURE_META[target]["max"], 45)
    sweep_rows = []
    for v in sweep_vals:
        r = row.copy()
        r[target] = float(v)
        sweep_rows.append(r)
    sweep_probs = pipeline.predict_proba(pd.DataFrame(sweep_rows)[FEATURES])[:, 0]

    return {
        "risk_label": "HIGH RISK" if pred == 0 else "LOW RISK",
        "is_malignant": pred == 0,
        "malignant_prob": round(malignant_prob, 4),
        "benign_prob": round(benign_prob, 4),
        "sweep": {
            "feature": target,
            "x": [round(float(x), 4) for x in sweep_vals],
            "y": [round(float(y), 4) for y in sweep_probs],
        },
    }


@app.post("/api/batch")
async def batch_predict(file: UploadFile = File(...)):
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}")

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required columns: {', '.join(missing)}")

    preds = pipeline.predict(df[FEATURES])
    probs = pipeline.predict_proba(df[FEATURES])[:, 0]
    results = []
    for idx, (p, pr) in enumerate(zip(preds, probs)):
        results.append(
            {
                "row": idx + 1,
                "triage": "High Risk" if int(p) == 0 else "Low Risk",
                "malignant_prob": round(float(pr) * 100, 1),
                **{f: round(float(df.iloc[idx][f]), 4) for f in FEATURES},
            }
        )
    return {"count": len(results), "results": results}
