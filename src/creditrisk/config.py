from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "sql"
KNOWLEDGE_DIR = ROOT / "knowledge"
DB_PATH = ROOT / "data" / "bank.db"
MODEL_PATH = ROOT / "artifacts" / "model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"

PURPOSES = ["home", "car", "education", "personal", "business"]
TARGET = "defaulted"
