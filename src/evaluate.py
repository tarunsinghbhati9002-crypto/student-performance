import json
from pathlib import Path

def read_metrics(path="reports/model_metrics.json"):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text())
