"""Feature engineering shared by training and serving (avoids train/serve skew)."""
import numpy as np
import pandas as pd

from .config import PURPOSES

NUMERIC = ["annual_income", "employment_years", "credit_score", "loan_amount",
           "term_months", "interest_rate", "emi", "dti", "loan_to_income"]
CATEGORICAL = ["purpose"]
FEATURES = NUMERIC + CATEGORICAL


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    r = out["interest_rate"] / 1200
    out["emi"] = out["loan_amount"] * r / (1 - np.power(1 + r, -out["term_months"]))
    out["dti"] = (out["existing_emi"] + out["emi"]) / (out["annual_income"] / 12)
    out["loan_to_income"] = out["loan_amount"] / out["annual_income"]
    unknown = set(out["purpose"]) - set(PURPOSES)
    if unknown:
        raise ValueError(f"unknown purpose: {sorted(unknown)}")
    return out
