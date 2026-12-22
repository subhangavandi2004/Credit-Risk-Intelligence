import json

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DB_PATH, METRICS_PATH, MODEL_PATH, PURPOSES, TARGET
from .data import build_database, query
from .features import CATEGORICAL, FEATURES, NUMERIC, add_features
from .torch_model import TorchClassifier


def make_pipeline(model) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(categories=[PURPOSES], sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def evaluate(pipe, X, y) -> dict:
    p = pipe.predict_proba(X)[:, 1]
    return {"roc_auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4)}


def train(db_path=DB_PATH, model_path=MODEL_PATH, metrics_path=METRICS_PATH) -> dict:
    df = add_features(query("training_data.sql", db_path))
    X, y = df[FEATURES], df[TARGET]
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42)

    models = {
        "logistic_regression": make_pipeline(LogisticRegression(max_iter=1000)),
        "gradient_boosting": make_pipeline(HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, random_state=42)),
        "pytorch_mlp": make_pipeline(TorchClassifier()),
    }
    validation = {name: evaluate(m.fit(X_tr, y_tr), X_val, y_val) for name, m in models.items()}
    best = max(validation, key=lambda n: validation[n]["roc_auc"])
    metrics = {"best_model": best, "default_rate": round(float(y.mean()), 4),
               "validation": validation, "test": evaluate(models[best], X_test, y_test)}

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"name": best, "model": models[best],
                 "explainer": models["logistic_regression"]}, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    if not DB_PATH.exists():
        build_database()
    print(json.dumps(train(), indent=2))


if __name__ == "__main__":
    # Import via the package so pickled classes are not tied to __main__.
    from creditrisk.train import main as run
    run()
