import pytest

from creditrisk.data import build_database
from creditrisk.train import train

GOOD = {"annual_income": 1_500_000, "employment_years": 10, "credit_score": 820, "existing_emi": 0,
        "loan_amount": 300_000, "term_months": 36, "interest_rate": 10.0, "purpose": "car"}
RISKY = {"annual_income": 300_000, "employment_years": 0.5, "credit_score": 520, "existing_emi": 9000,
         "loan_amount": 800_000, "term_months": 36, "interest_rate": 18.0, "purpose": "business"}


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    d = tmp_path_factory.mktemp("cr")
    db, model, metrics = d / "bank.db", d / "model.joblib", d / "metrics.json"
    build_database(db, n=3000)
    return {"db": db, "model": model, "metrics": train(db, model, metrics)}
