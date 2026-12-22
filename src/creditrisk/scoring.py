import joblib
import pandas as pd

from .config import MODEL_PATH
from .features import FEATURES, NUMERIC, add_features

LOW, HIGH = 0.08, 0.25
MAX_DTI, MIN_SCORE = 0.50, 600


class Scorer:
    def __init__(self, path=MODEL_PATH):
        # joblib files can run code when loaded: only load models you trained yourself.
        bundle = joblib.load(path)
        self.name, self.model, self.explainer = bundle["name"], bundle["model"], bundle["explainer"]

    def risk_drivers(self, X: pd.DataFrame, top: int = 3) -> list[str]:
        """Numeric factors raising risk most, from the logistic regression (a guide, not proof)."""
        z = self.explainer.named_steps["prep"].transform(X)[0][:len(NUMERIC)]
        contrib = z * self.explainer.named_steps["model"].coef_[0][:len(NUMERIC)]
        ranked = sorted(zip(NUMERIC, contrib), key=lambda t: -t[1])
        return [name for name, value in ranked[:top] if value > 0]

    def score(self, application: dict) -> dict:
        df = add_features(pd.DataFrame([application]))
        X = df[FEATURES]
        pd_ = float(self.model.predict_proba(X)[0, 1])
        dti = float(df["dti"].iloc[0])

        band = "low" if pd_ < LOW else "medium" if pd_ < HIGH else "high"
        decision = {"low": "approve", "medium": "manual_review", "high": "decline"}[band]
        flags = []
        if dti > MAX_DTI:
            flags.append(f"debt-to-income {dti:.0%} is above the {MAX_DTI:.0%} limit")
        if application["credit_score"] < MIN_SCORE:
            flags.append(f"credit score is below {MIN_SCORE}")
        if flags and decision == "approve":
            decision = "manual_review"

        return {"probability_of_default": round(pd_, 4), "risk_band": band, "decision": decision,
                "dti": round(dti, 4), "monthly_emi": round(float(df["emi"].iloc[0]), 2),
                "policy_flags": flags, "risk_drivers": self.risk_drivers(X), "model": self.name}
