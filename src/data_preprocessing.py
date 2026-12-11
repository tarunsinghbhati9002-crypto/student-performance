from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [
    "attendance", "previous_marks", "assignment_score",
    "internal_marks", "study_hours", "backlogs"
]
TARGET = "performance"
CATEGORIES = ["Excellent", "Good", "Average", "At Risk"]


def generate_sample_data(n=600, seed=42):
    """Create clearly synthetic demonstration data (not real student records)."""
    rng = np.random.default_rng(seed)
    attendance = rng.uniform(35, 100, n)
    previous = rng.uniform(25, 100, n)
    assignment = rng.uniform(20, 100, n)
    internal = rng.uniform(20, 100, n)
    study = rng.uniform(0, 8, n)
    backlogs = rng.integers(0, 5, n)
    score = (
        0.20 * attendance + 0.25 * previous + 0.15 * assignment
        + 0.25 * internal + 2.4 * study - 5.0 * backlogs
        + rng.normal(0, 7, n)
    )
    # Rule-based labels make a useful, reproducible teaching dataset.
    labels = np.where(
        (score >= 78) & (attendance >= 70) & (backlogs <= 1), "Excellent",
        np.where(score >= 62, "Good",
                 np.where(score >= 46, "Average", "At Risk"))
    )
    return pd.DataFrame({
        "student_id": [f"STU-{i+1:04d}" for i in range(n)],
        "attendance": attendance.round(1),
        "previous_marks": previous.round(1),
        "assignment_score": assignment.round(1),
        "internal_marks": internal.round(1),
        "study_hours": study.round(1),
        "backlogs": backlogs,
        TARGET: labels
    })


def validate_dataframe(df, require_min_rows=True):
    """Validate and clean a student performance dataset without leaking test medians."""
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    cleaned = df.dropna(subset=[TARGET]).copy()
    cleaned[TARGET] = cleaned[TARGET].astype(str).str.strip()

    invalid_labels = sorted(set(cleaned[TARGET].unique()) - set(CATEGORIES))
    if invalid_labels:
        raise ValueError(
            f"Unsupported performance labels: {', '.join(invalid_labels)}. "
            f"Allowed values: {', '.join(CATEGORIES)}."
        )

    for col in FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if require_min_rows:
        if len(cleaned) < 10:
            raise ValueError("Dataset must contain at least 10 valid rows for training and evaluation.")
        if cleaned[TARGET].nunique() < 2:
            raise ValueError("Dataset must contain at least two performance categories.")

    return cleaned


def next_student_id(df):
    """Suggest the next sequential STU-XXXX identifier based on existing rows."""
    max_num = len(df)
    if "student_id" in df.columns:
        extracted = df["student_id"].astype(str).str.extract(r"(\d+)$", expand=False).dropna()
        if not extracted.empty:
            max_num = max(max_num, int(extracted.astype(int).max()))
    return f"STU-{max_num + 1:04d}"


def add_student_record(student_id, values, performance_label, path="data/student_data.csv"):
    """Validate and append a single student record to the dataset CSV."""
    clean_id = str(student_id).strip()
    if not clean_id:
        raise ValueError("Student ID is required.")
    if performance_label not in CATEGORIES:
        raise ValueError(f"Performance must be one of: {', '.join(CATEGORIES)}.")

    df = load_or_create_data(path)
    if "student_id" not in df.columns:
        df.insert(0, "student_id", [f"STU-{i+1:04d}" for i in range(len(df))])
    elif (df["student_id"].astype(str).str.strip().str.lower() == clean_id.lower()).any():
        raise ValueError(f"Student ID '{clean_id}' already exists in the dataset.")

    new_row = {
        "student_id": clean_id,
        **{col: int(values[col]) if col == "backlogs" else round(float(values[col]), 1) for col in FEATURES},
        TARGET: performance_label,
    }
    updated = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    validated = validate_dataframe(updated, require_min_rows=False)
    validated.to_csv(path, index=False)
    return validated


def load_or_create_data(path="data/student_data.csv"):
    """Load the dataset from disk, creating synthetic data on first launch if absent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        generate_sample_data().to_csv(path, index=False)
    df = pd.read_csv(path)
    return validate_dataframe(df, require_min_rows=False)
