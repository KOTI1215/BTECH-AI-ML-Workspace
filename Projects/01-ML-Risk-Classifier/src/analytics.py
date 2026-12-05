from datetime import datetime
import numpy as np
import pandas as pd


def compute_sensitivity_sweep(
    pipeline,
    base_inputs: dict[str, float],
    features: list[str],
    target_feature: str,
    min_val: float,
    max_val: float,
    steps: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    sweep_vals = np.linspace(min_val, max_val, steps)
    rows = []
    for val in sweep_vals:
        row = base_inputs.copy()
        row[target_feature] = float(val)
        rows.append(row)
    sweep_df = pd.DataFrame(rows)[features]
    probs = pipeline.predict_proba(sweep_df)[:, 0]
    return sweep_vals, probs


def build_deviation_table(
    user_inputs: dict[str, float],
    baselines: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    rows = []
    for feat in features:
        val = user_inputs[feat]
        benign_ref = float(baselines.loc[1, feat])
        malignant_ref = float(baselines.loc[0, feat])
        pct_diff = ((val - benign_ref) / benign_ref) * 100
        rows.append(
            {
                "Biomarker": feat.title(),
                "Sample": round(val, 4),
                "Benign Mean": round(benign_ref, 4),
                "Malignant Mean": round(malignant_ref, 4),
                "Delta vs. Benign": f"{pct_diff:+.1f}%",
            }
        )
    return pd.DataFrame(rows)


def format_case_report(
    case_id: str,
    prediction: int,
    malignant_prob: float,
    benign_prob: float,
    user_inputs: dict[str, float],
    features: list[str],
) -> str:
    label = "ELEVATED RISK (Malignant Morphology)" if prediction == 0 else "LOW RISK (Benign Morphology)"
    lines = [
        "CELLMORPHIX — CYTOLOGY TRIAGE REPORT",
        f"Case Reference : {case_id}",
        f"Generated At   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 54,
        f"Classification : {label}",
        f"Malignant Prob : {malignant_prob:.2%}",
        f"Benign Prob    : {benign_prob:.2%}",
        "",
        "MEASURED NUCLEAR PARAMETERS:",
    ]
    for feat in features:
        lines.append(f"  - {feat.title():<18}: {user_inputs[feat]:.4f}")
    lines.extend(
        [
            "=" * 54,
            "Disclaimer: Decision-support research prototype only.",
        ]
    )
    return "\n".join(lines)
