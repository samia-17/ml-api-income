"""Model loading + prediction logic (no FastAPI imports, so it is easy to test)."""
import math
import pickle
from pathlib import Path

import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class ModelStore:
    def __init__(self):
        self.bundles = {}

    def load(self, directory: Path = MODELS_DIR):
        """Load every *_model.pkl saved by the notebooks."""
        for path in sorted(Path(directory).glob("*_model.pkl")):
            with open(path, "rb") as f:
                bundle = pickle.load(f)
            self.bundles[bundle["task"]] = bundle
        return self

    def tasks(self):
        return [
            {
                "task": b["task"],
                "title": b["title"],
                "description": b.get("description", ""),
                "model": b.get("model_name", ""),
                "kind": b["kind"],
                "metrics": b.get("metrics", {}),
            }
            for b in self.bundles.values()
        ]

    def get(self, task: str) -> dict:
        if task not in self.bundles:
            raise KeyError(task)
        return self.bundles[task]

    def schema(self, task: str) -> dict:
        b = self.get(task)
        return {"features": b["features"], "fields": b["schema"]}

    def _frame(self, bundle: dict, values: dict) -> pd.DataFrame:
        feats, schema = bundle["features"], bundle["schema"]
        missing = [f for f in feats if values.get(f) in (None, "")]
        if missing:
            raise ValueError("Missing fields: " + ", ".join(missing))

        row = {}
        for f in feats:
            spec = schema[f]
            if spec["type"] == "number":
                try:
                    num = float(values[f])
                except (TypeError, ValueError):
                    raise ValueError(f"'{f}' must be a number")
                if not math.isfinite(num):
                    raise ValueError(f"'{f}' must be a finite number")
                if "ge" in spec and num < spec["ge"]:
                    raise ValueError(f"'{f}' must be >= {spec['ge']:g}")
                row[f] = num
            else:
                val = str(values[f])
                if val not in spec["options"]:
                    raise ValueError(f"'{f}' must be one of: {', '.join(spec['options'])}")
                row[f] = val
        return pd.DataFrame([row], columns=feats)

    def predict(self, task: str, values: dict) -> dict:
        b = self.get(task)
        df = self._frame(b, values)

        if b["kind"] == "multiclass":
            scaled = b["scaler"].transform(df)
            model = b["model"]
            proba = model.predict_proba(scaled)[0]
            classes = [b["classes"][int(c)] for c in model.classes_]
            idx = int(model.predict(scaled)[0])
            label = b["classes"][idx]
            probs = {c: float(p) for c, p in zip(classes, proba)}
            return {"label": label, "confidence": probs[label], "probabilities": probs}

        # binary (churn): positive-class probability + tuned threshold
        p = float(b["model"].predict_proba(df)[0, 1])
        thr = float(b.get("threshold", 0.5))
        pos, neg = b["labels"]["positive"], b["labels"]["negative"]
        label = pos if p >= thr else neg
        probs = {pos: p, neg: 1.0 - p}
        return {
            "label": label,
            "confidence": probs[label],
            "probabilities": probs,
            "threshold": thr,
        }
