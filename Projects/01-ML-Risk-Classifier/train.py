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

SELECTED_FEATURES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
]


def build_and_evaluate() -> None:
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.frame[SELECTED_FEATURES].copy()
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
                    n_estimators=200,
                    max_depth=8,
                    min_samples_split=4,
                    random_state=42,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "malignant_recall": float(recall_score(y_test, y_pred, pos_label=0)),
        "malignant_precision": float(precision_score(y_test, y_pred, pos_label=0)),
        "cv_auc_mean": float(cv_scores.mean()),
        "total_samples": int(len(X)),
    }

    combined = X.copy()
    combined["target"] = y
    class_baselines = combined.groupby("target")[SELECTED_FEATURES].mean()

    importances = pd.Series(
        pipeline.named_steps["classifier"].feature_importances_,
        index=SELECTED_FEATURES,
    ).sort_values(ascending=True)

    artifact = {
        "pipeline": pipeline,
        "features": SELECTED_FEATURES,
        "summary_stats": X.describe(),
        "class_baselines": class_baselines,
        "feature_importances": importances,
        "metrics": metrics,
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ARTIFACT_PATH)
    print(
        f"Saved model artifact -> {ARTIFACT_PATH} | "
        f"Accuracy: {metrics['test_accuracy']:.2%} | "
        f"ROC-AUC: {metrics['roc_auc']:.4f} | "
        f"5-Fold CV AUC: {metrics['cv_auc_mean']:.4f}"
    )


if __name__ == "__main__":
    build_and_evaluate()
