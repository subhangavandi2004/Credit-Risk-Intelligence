import pandas as pd
import pytest
from conftest import GOOD

from creditrisk.data import query
from creditrisk.features import add_features


def test_sql_returns_one_row_per_loan(artifacts):
    df = query("training_data.sql", artifacts["db"])
    assert len(df) == 3000 and df.loan_id.is_unique
    assert "days_past_due" not in df.columns  # no leakage


def test_portfolio_query(artifacts):
    df = query("portfolio.sql", artifacts["db"])
    assert df.loans.sum() == 3000 and df.default_rate.between(0, 1).all()


def test_emi_and_dti():
    row = add_features(pd.DataFrame([{**GOOD, "loan_amount": 100_000, "term_months": 12,
                                      "interest_rate": 12.0}])).iloc[0]
    assert row.emi == pytest.approx(8884.88, abs=0.01)
    assert row.dti == pytest.approx(8884.88 / 125_000, abs=1e-6)


def test_unknown_purpose_rejected():
    with pytest.raises(ValueError):
        add_features(pd.DataFrame([{**GOOD, "purpose": "crypto"}]))
