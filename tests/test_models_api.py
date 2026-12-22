import pytest
from conftest import GOOD, RISKY
from fastapi.testclient import TestClient

from creditrisk.api import create_app
from creditrisk.rag import NOT_FOUND, PolicyRAG


@pytest.fixture(scope="module")
def client(artifacts):
    with TestClient(create_app(artifacts["model"], artifacts["db"])) as c:
        yield c


def test_models_beat_random(artifacts):
    assert all(m["roc_auc"] > 0.7 for m in artifacts["metrics"]["validation"].values())


def test_good_vs_risky(client):
    good = client.post("/score", json=GOOD).json()
    risky = client.post("/score", json=RISKY).json()
    assert good["probability_of_default"] < risky["probability_of_default"]
    assert good["decision"] == "approve" and risky["decision"] == "decline"
    assert risky["policy_flags"] and risky["policy_references"]


@pytest.mark.parametrize("change", [{"credit_score": 1000}, {"annual_income": 0},
                                    {"purpose": "crypto"}, {"gender": "x"}])
def test_invalid_input_rejected(client, change):
    assert client.post("/score", json={**GOOD, **change}).status_code == 422


def test_ask_and_portfolio(client):
    body = client.post("/ask", json={"question": "What is the debt-to-income limit?"}).json()
    assert "50%" in body["answer"] and "Debt-to-income" in body["sources"][0]
    assert len(client.get("/portfolio").json()) == 5


def test_rag_says_when_it_does_not_know():
    assert PolicyRAG().answer("Who won the cricket match?")["answer"] == NOT_FOUND
