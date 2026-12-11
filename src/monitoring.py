from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
from src.data_preprocessing import FEATURES

LOG_PATH = Path("reports/prediction_log.csv")


def log_prediction(student_id, values, prediction, confidence, model_version):
    """Append a single inference event to the prediction log CSV."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "student_id": student_id,
        **values,
        "prediction": prediction,
        "confidence": confidence,
        "model_version": model_version
    }
    needs_header = not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0
    pd.DataFrame([row]).to_csv(
        LOG_PATH, mode="a", header=needs_header, index=False
    )


def load_prediction_log():
    """Load logged prediction events, returning an empty DataFrame if none exist."""
    if not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(LOG_PATH)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def drift_summary(reference_df, current_df):
    """Simple mean-shift indicator; a teaching/demo monitor, not a formal drift test."""
    rows = []
    if current_df.empty:
        return pd.DataFrame(columns=["feature", "reference_mean", "recent_mean", "relative_change_pct"])
    for col in FEATURES:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref = pd.to_numeric(reference_df[col], errors="coerce").dropna()
        cur = pd.to_numeric(current_df[col], errors="coerce").dropna()
        if len(ref) and len(cur):
            base = float(ref.mean())
            recent = float(cur.mean())
            change = abs(recent - base) / max(abs(base), 1e-6) * 100
            rows.append({
                "feature": col,
                "reference_mean": round(base, 2),
                "recent_mean": round(recent, 2),
                "relative_change_pct": round(change, 2)
            })
    return pd.DataFrame(rows)
