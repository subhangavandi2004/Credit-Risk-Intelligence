from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .config import DB_PATH, MODEL_PATH
from .data import query
from .rag import PolicyRAG
from .scoring import Scorer


class LoanApplication(BaseModel):
    model_config = ConfigDict(extra="forbid")
    annual_income: float = Field(gt=0, allow_inf_nan=False)
    employment_years: float = Field(ge=0, le=60)
    credit_score: int = Field(ge=300, le=900)
    existing_emi: float = Field(ge=0, allow_inf_nan=False)
    loan_amount: float = Field(gt=0, allow_inf_nan=False)
    term_months: int = Field(ge=6, le=360)
    interest_rate: float = Field(gt=0, le=60)
    purpose: Literal["home", "car", "education", "personal", "business"]


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def create_app(model_path=MODEL_PATH, db_path=DB_PATH) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.rag = PolicyRAG()
        app.state.scorer = Scorer(model_path) if model_path.exists() else None
        yield

    app = FastAPI(title="Credit Risk & Loan Intelligence API", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "model_loaded": request.app.state.scorer is not None}

    @app.post("/score")
    def score(application: LoanApplication, request: Request):
        scorer = request.app.state.scorer
        if scorer is None:
            raise HTTPException(503, "Model not trained. Run: python -m creditrisk.train")
        result = scorer.score(application.model_dump())
        topic = " ".join(result["policy_flags"]) or f"{result['risk_band']} risk decision"
        result["policy_references"] = [h["source"] for h in request.app.state.rag.retrieve(topic, k=2)]
        return result

    @app.post("/ask")
    def ask(body: Question, request: Request):
        return request.app.state.rag.answer(body.question)

    @app.get("/portfolio")
    def portfolio():
        if not db_path.exists():
            raise HTTPException(503, "Database not built. Run: python -m creditrisk.train")
        return query("portfolio.sql", db_path).to_dict(orient="records")

    return app


app = create_app()
