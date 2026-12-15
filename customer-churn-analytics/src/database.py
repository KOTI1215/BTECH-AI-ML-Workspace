import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DB_PATH = Path("data/churn.db")

def init_database(seed: int = 42) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        return
    rng = np.random.default_rng(seed)
    n = 2500
    tenure = rng.integers(1, 73, size=n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.24, 0.21])
    internet = rng.choice(["Fiber optic", "DSL", "No"], size=n, p=[0.45, 0.35, 0.20])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], size=n, p=[0.34, 0.22, 0.22, 0.22])
    tech_support = rng.choice(["Yes", "No"], size=n, p=[0.35, 0.65])
    tickets = rng.poisson(1.4, size=n)
    base_charge = np.where(internet == "Fiber optic", 78.0, np.where(internet == "DSL", 52.0, 24.0))
    monthly_charges = np.round(np.clip(base_charge + rng.normal(8, 12, size=n), 19.0, 125.0), 2)
    total_charges = np.round(monthly_charges * tenure + rng.normal(0, 15, size=n), 2)

    logit = (
        -1.35
        + np.where(contract == "Month-to-month", 1.45, np.where(contract == "One year", 0.15, -0.95))
        + np.where(internet == "Fiber optic", 0.65, 0.0)
        + np.where(payment == "Electronic check", 0.45, 0.0)
        + np.where(tech_support == "No", 0.42, -0.25)
        + 0.28 * tickets
        + 0.015 * (monthly_charges - 65.0)
        - 0.032 * tenure
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"CUST-{10000 + i}" for i in range(n)],
        "tenure": tenure,
        "contract": contract,
        "internet_service": internet,
        "payment_method": payment,
        "tech_support": tech_support,
        "support_tickets": tickets,
        "monthly_charges": monthly_charges,
        "total_charges": np.maximum(total_charges, monthly_charges),
        "churn": churn,
    })
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("customers", conn, if_exists="replace", index=False)

def load_customers() -> pd.DataFrame:
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("SELECT * FROM customers", conn)

def get_sql_cohort_summary() -> pd.DataFrame:
    init_database()
    query = """
    SELECT
        contract AS Contract_Type,
        COUNT(*) AS Total_Customers,
        ROUND(AVG(monthly_charges), 2) AS Avg_Monthly_Spend,
        ROUND(AVG(tenure), 1) AS Avg_Tenure_Months,
        ROUND(100.0 * SUM(churn) / COUNT(*), 1) AS Churn_Rate_Pct,
        ROUND(SUM(CASE WHEN churn = 1 THEN monthly_charges ELSE 0 END), 2) AS Monthly_Revenue_At_Risk
    FROM customers
    GROUP BY contract
    ORDER BY Churn_Rate_Pct DESC
    """
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn)
