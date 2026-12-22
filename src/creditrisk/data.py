"""Synthetic loan data. No real customer information is used."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DB_PATH, PURPOSES, SQL_DIR


def generate(n: int = 8000, seed: int = 42):
    rng = np.random.default_rng(seed)
    ids = np.arange(1, n + 1)
    income = np.round(rng.lognormal(13.5, 0.5, n), 0)
    customers = pd.DataFrame({
        "customer_id": ids,
        "annual_income": income,
        "employment_years": np.round(np.clip(rng.gamma(2.0, 3.0, n), 0, 35), 1),
        "credit_score": np.clip(rng.normal(700, 75, n), 300, 900).astype(int),
        "existing_emi": np.round(income / 12 * rng.beta(2, 9, n), 0),
    })
    term = rng.choice([12, 24, 36, 60, 120], n, p=[0.1, 0.2, 0.3, 0.25, 0.15])
    amount = np.round(income * rng.lognormal(-0.9, 0.55, n), -3).clip(10000)
    rate = np.round(np.clip(rng.normal(12, 2.5, n), 7, 24), 2)
    purpose = rng.choice(PURPOSES, n, p=[0.2, 0.2, 0.1, 0.35, 0.15])

    r = rate / 1200
    emi = amount * r / (1 - (1 + r) ** -term)
    dti = (customers.existing_emi + emi) / (income / 12)
    logit = (-2.4
             - 0.012 * (customers.credit_score - 700)
             + 3.0 * (dti - 0.4)
             - 0.07 * (customers.employment_years - 6)
             + 0.45 * (purpose == "business") + 0.25 * (purpose == "personal")
             + rng.normal(0, 0.4, n))
    defaulted = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    loans = pd.DataFrame({
        "loan_id": ids, "customer_id": ids, "loan_amount": amount, "term_months": term,
        "interest_rate": rate, "purpose": purpose, "defaulted": defaulted,
    })
    months = 6
    late = rng.random((n, months)) < np.where(defaulted[:, None] == 1, 0.55, 0.05)
    dpd = np.where(late, rng.integers(1, 90, (n, months)), 0)
    repayments = pd.DataFrame({
        "loan_id": np.repeat(ids, months),
        "month": np.tile(np.arange(1, months + 1), n),
        "days_past_due": dpd.ravel(),
    })
    return customers, loans, repayments


def build_database(path: Path = DB_PATH, n: int = 8000, seed: int = 42) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    customers, loans, repayments = generate(n, seed)
    con = sqlite3.connect(path)
    try:
        con.executescript((SQL_DIR / "schema.sql").read_text())
        for name, df in [("customers", customers), ("loans", loans), ("repayments", repayments)]:
            df.to_sql(name, con, if_exists="append", index=False)
        con.commit()
    finally:
        con.close()
    return path


def query(sql_file: str, path: Path = DB_PATH) -> pd.DataFrame:
    con = sqlite3.connect(path)
    try:
        return pd.read_sql_query((SQL_DIR / sql_file).read_text(), con)
    finally:
        con.close()
