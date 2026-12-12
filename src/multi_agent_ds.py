from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class DatasetArtifact:
    frame: pd.DataFrame
    source: str
    target: str


class LoaderAgent:
    """Loads public data and records a transparent fallback."""

    def run(self) -> DatasetArtifact:
        try:
            import seaborn as sns
            frame = sns.load_dataset("titanic")
            return DatasetArtifact(frame=frame, source="seaborn titanic dataset", target="survived")
        except Exception:
            rng = np.random.default_rng(42)
            n = 891
            sex = rng.choice(["male", "female"], n, p=[0.65, 0.35])
            pclass = rng.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
            age = np.clip(rng.normal(30, 14, n), 0.5, 80)
            fare = np.clip((4 - pclass) * 18 + rng.normal(10, 12, n), 4, 250)
            sibsp = rng.poisson(0.5, n).clip(0, 4)
            parch = rng.poisson(0.35, n).clip(0, 3)
            logit = 1.3 * (sex == "female") - 0.9 * (pclass - 1) - 0.018 * (age - 30) - 0.12 * sibsp
            prob = 1 / (1 + np.exp(-logit))
            survived = rng.binomial(1, prob)
            frame = pd.DataFrame({"survived": survived, "sex": sex, "pclass": pclass,
                                  "age": age, "fare": fare, "sibsp": sibsp, "parch": parch})
            frame.loc[rng.random(n) < 0.08, "age"] = np.nan
            return DatasetArtifact(frame=frame, source="deterministic local fallback (synthetic)", target="survived")


class ProfilingAgent:
    def run(self, artifact: DatasetArtifact) -> dict[str, Any]:
        frame = artifact.frame
        return {
            "source": artifact.source,
            "rows": int(len(frame)),
            "columns": list(frame.columns),
            "target": artifact.target,
            "missing_by_column": {k: int(v) for k, v in frame.isna().sum().items()},
            "duplicate_rows": int(frame.duplicated().sum()),
            "target_counts": {str(k): int(v) for k, v in frame[artifact.target].value_counts(dropna=False).items()},
        }


class ModelingAgent:
    features = ["pclass", "sex", "age", "sibsp", "parch", "fare"]
    numeric = ["pclass", "age", "sibsp", "parch", "fare"]
    categorical = ["sex"]

    def _preprocessor(self) -> ColumnTransformer:
        return ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), self.numeric),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), self.categorical),
        ])

    def run(self, development: pd.DataFrame, target: str) -> dict[str, Pipeline]:
        X = development[self.features]
        y = development[target]
        models = {
            "baseline_majority": Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
            "logistic_regression": Pipeline([("preprocess", self._preprocessor()),
                                              ("model", LogisticRegression(max_iter=1000, random_state=42))]),
        }
        for model in models.values():
            model.fit(X, y)
        return models


class ValidationAgent:
    @staticmethod
    def metrics(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        pred = model.predict(X)
        score = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else pred
        return {"accuracy": float(accuracy_score(y, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y, score)),
                "pr_auc": float(average_precision_score(y, score))}

    def run(self, models: dict[str, Pipeline], holdout: pd.DataFrame, target: str, features: list[str]) -> tuple[dict[str, Any], pd.DataFrame]:
        X, y = holdout[features], holdout[target]
        results = {name: self.metrics(model, X, y) for name, model in models.items()}
        chosen = "logistic_regression"
        pred = models[chosen].predict(X)
        proba = models[chosen].predict_proba(X)[:, 1]
        predictions = holdout[[target]].copy()
        predictions["prediction"] = pred
        predictions["probability"] = proba
        return {"holdout_metrics": results, "selected_model": chosen, "holdout_rows": int(len(holdout))}, predictions


def run(output_dir: str | Path = "outputs") -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    artifact = LoaderAgent().run()
    profiling = ProfilingAgent().run(artifact)
    development, holdout = train_test_split(artifact.frame, test_size=0.2, random_state=42,
                                            stratify=artifact.frame[artifact.target])
    models = ModelingAgent().run(development, artifact.target)
    validation, predictions = ValidationAgent().run(models, holdout, artifact.target, ModelingAgent.features)
    report = {"profiling": profiling, "validation": validation,
              "leakage_controls": ["stratified 80/20 split", "hold-out excluded from fitting and selection",
                                    "imputation/encoding/scaling inside Pipeline", "baseline included"]}
    (output / "profile.json").write_text(json.dumps(profiling, indent=2))
    (output / "metrics.json").write_text(json.dumps(validation, indent=2))
    predictions.to_csv(output / "holdout_predictions.csv", index=False)
    metrics = validation["holdout_metrics"]
    lines = ["# Run summary", "", f"Data source: {artifact.source}", f"Rows: {profiling['rows']}",
             f"Hold-out rows: {validation['holdout_rows']}", "", "## Hold-out metrics", "",
             "| Model | Accuracy | Balanced accuracy | F1 | ROC-AUC | PR-AUC |", "|---|---:|---:|---:|---:|---:|"]
    for name, m in metrics.items():
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['balanced_accuracy']:.3f} | {m['f1']:.3f} | {m['roc_auc']:.3f} | {m['pr_auc']:.3f} |")
    lines += ["", "Selected model: logistic_regression", "", "The hold-out was evaluated after model fitting and was not used for preprocessing, selection, or tuning."]
    (output / "run_summary.md").write_text("\n".join(lines) + "\n")
    return report
