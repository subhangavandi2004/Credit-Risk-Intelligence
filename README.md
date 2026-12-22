# AI-Powered Banking Credit Risk & Loan Intelligence System

Predicts the probability that a loan applicant defaults, gives a decision with reasons,
and answers credit policy questions. **All data and policies are synthetic.**

## Architecture
    Synthetic data -> SQLite (SQL) -> Pandas / PySpark features
      -> scikit-learn + PyTorch models -> FastAPI <- RAG over policy documents

## Run it (Python 3.11+, Java 17+ for Spark)
    python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
    pip install -r requirements.txt && pip install -e .
    python -m creditrisk.train          # build database, train and compare models
    python -m creditrisk.spark_etl      # PySpark batch features (Parquet)
    pytest -q
    uvicorn creditrisk.api:app --reload # open http://127.0.0.1:8000/docs

## API
| Endpoint | What it does |
|---|---|
| GET /health | Service and model status |
| POST /score | Default probability, risk band, decision, reasons, policy references |
| POST /ask | Answer from policy documents, with source |
| GET /portfolio | Default and delinquency rates by loan purpose (SQL) |

Example `/score` body:

    {"annual_income": 900000, "employment_years": 4, "credit_score": 710, "existing_emi": 8000,
     "loan_amount": 500000, "term_months": 36, "interest_rate": 12.5, "purpose": "personal"}

## Design choices
- Three models (logistic regression, gradient boosting, PyTorch MLP) are picked on a validation
  set; the test set is used once.
- Repayment history is excluded from training to avoid data leakage.
- One feature function serves training and the API; a test checks PySpark matches it.
- No gender, religion, caste or other protected attributes are used.
- RAG uses TF-IDF retrieval and quotes the policy. Plug an LLM in with `PolicyRAG(generator=fn)`.

## Limits
Results on synthetic data say nothing about real borrowers. The API has no authentication,
and real lending would need fairness testing, probability calibration checks, monitoring,
audit logs and regulatory review.
