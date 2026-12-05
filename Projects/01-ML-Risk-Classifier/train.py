from pathlib import Path
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ARTIFACT_PATH = Path("Projects/01-ML-Risk-Classifier/model.joblib")

FEATURES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
]


def train_pipeline() -> None:
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.frame[FEATURES].copy()
    y = dataset.target.copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=220,
                    max_depth=8,
                    min_samples_split=4,
                    random_state=42,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = float(cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc").mean())

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    combined = X.copy()
    combined["target"] = y
    baselines = combined.groupby("target")[FEATURES].mean()

    importances = pd.Series(
        pipeline.named_steps["classifier"].feature_importances_, index=FEATURES
    ).sort_values(ascending=False)

    feature_meta = {}
    for feat in FEATURES:
        feature_meta[feat] = {
            "label": feat.replace("mean ", "").title(),
            "min": round(float(X[feat].min()), 4),
            "max": round(float(X[feat].max()), 4),
            "mean": round(float(X[feat].mean()), 4),
            "benign_mean": round(float(baselines.loc[1, feat]), 4),
            "malignant_mean": round(float(baselines.loc[0, feat]), 4),
            "importance": round(float(importances[feat]), 4),
        }

    artifact = {
        "pipeline": pipeline,
        "features": FEATURES,
        "feature_meta": feature_meta,
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_auc": round(cv_auc, 4),
            "malignant_recall": round(float(recall_score(y_test, y_pred, pos_label=0)), 4),
            "malignant_precision": round(float(precision_score(y_test, y_pred, pos_label=0)), 4),
            "cohort_size": int(len(X)),
        },
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ARTIFACT_PATH)
    print(f"Artifact saved -> {ARTIFACT_PATH} | Accuracy: {artifact['metrics']['accuracy']:.2%} | ROC-AUC: {artifact['metrics']['roc_auc']:.4f}")


if __name__ == "__main__":
    train_pipeline()
