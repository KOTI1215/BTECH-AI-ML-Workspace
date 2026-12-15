from src.database import load_customers, get_sql_cohort_summary
from src.ml_engine import train_churn_models, predict_customer_risk

def test_sql_cohort_summary_returns_three_contracts():
    cohort = get_sql_cohort_summary()
    assert len(cohort) == 3
    assert "Churn_Rate_Pct" in cohort.columns

def test_model_training_achieves_strong_auc():
    df = load_customers()
    bundle = train_churn_models(df)
    top_auc = bundle["leaderboard"].iloc[0]["ROC-AUC"]
    assert top_auc > 0.75

def test_retention_intervention_lowers_churn_risk():
    df = load_customers()
    model = train_churn_models(df)["best_model"]
    high_risk = {
        "tenure": 2, "support_tickets": 5, "monthly_charges": 98.0, "total_charges": 196.0,
        "contract": "Month-to-month", "internet_service": "Fiber optic",
        "payment_method": "Electronic check", "tech_support": "No",
    }
    saved = {**high_risk, "contract": "Two year", "tech_support": "Yes", "support_tickets": 0}
    assert predict_customer_risk(model, saved)["risk_score"] < predict_customer_risk(model, high_risk)["risk_score"]
