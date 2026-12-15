from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = ["tenure", "support_tickets", "monthly_charges", "total_charges"]
CAT_COLS = ["contract", "internet_service", "payment_method", "tech_support"]
FEATURE_COLS = NUM_COLS + CAT_COLS

def train_churn_models(df: pd.DataFrame) -> Dict[str, Any]:
    X = df[FEATURE_COLS]
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])

    candidates = {
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=140, learning_rate=0.06, max_depth=3, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=160, max_depth=8, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
    }

    leaderboard = []
    trained_pipelines = {}
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        leaderboard.append({
            "Model": name,
            "ROC-AUC": round(float(roc_auc_score(y_test, probs)), 4),
            "F1-Score": round(float(f1_score(y_test, preds)), 4),
            "Precision": round(float(precision_score(y_test, preds)), 4),
            "Recall": round(float(recall_score(y_test, preds)), 4),
        })
        trained_pipelines[name] = pipe

    leaderboard_df = pd.DataFrame(leaderboard).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    best_name = leaderboard_df.iloc[0]["Model"]
    return {
        "best_model": trained_pipelines[best_name],
        "best_model_name": best_name,
        "leaderboard": leaderboard_df,
    }

def predict_customer_risk(model: Pipeline, profile: Dict[str, Any]) -> Dict[str, Any]:
    row = pd.DataFrame([profile])[FEATURE_COLS]
    prob = float(model.predict_proba(row)[0, 1])
    score = round(prob * 100.0, 1)

    drivers = {
        "Month-to-Month Contract": 26.0 if profile["contract"] == "Month-to-month" else (-14.0 if profile["contract"] == "Two year" else 3.0),
        "Support Ticket Friction": round((profile["support_tickets"] - 1.2) * 8.5, 1),
        "Low Tenure Vulnerability": round(max(0, (24 - profile["tenure"]) * 0.9), 1),
        "Monthly Spend Pressure": round((profile["monthly_charges"] - 60.0) * 0.35, 1),
        "No Tech Support Add-on": 11.5 if profile["tech_support"] == "No" else -6.5,
        "Electronic Check Friction": 9.0 if profile["payment_method"] == "Electronic check" else -2.0,
    }
    tier = "CRITICAL RISK" if score >= 65 else ("ELEVATED RISK" if score >= 35 else "HEALTHY RETENTION")
    return {"probability": prob, "risk_score": score, "tier": tier, "drivers": drivers}
