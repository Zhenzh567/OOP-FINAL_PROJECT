"""Запуск классификации Iris из командной строки.

Паттерны:
- Strategy (MODEL_REGISTRY, METRIC_REGISTRY) — модель и метрика как
  взаимозаменяемые объекты; добавление реализации = строка в реестре.
- Template Method (Pipeline) — фиксирует порядок шагов и инвариант
  "preprocessing.fit вызывается только на train".
"""
from __future__ import annotations

import argparse
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ---------- Конфигурация ----------

@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "iris"
    model: str = "logreg"
    metric: str = "accuracy"
    test_size: float = 0.2
    random_state: int = 42


# ---------- Strategy: модели ----------

class ModelStrategy(ABC):
    @abstractmethod
    def build(self): ...


class LogRegStrategy(ModelStrategy):
    def build(self):
        return LogisticRegression(max_iter=1000, random_state=42)


class DecisionTreeStrategy(ModelStrategy):
    def build(self):
        return DecisionTreeClassifier(random_state=42)


class RFStrategy(ModelStrategy):
    def build(self):
        return RandomForestClassifier(n_estimators=100, random_state=42)


MODEL_REGISTRY: dict[str, type[ModelStrategy]] = {
    "logreg": LogRegStrategy,
    "decision_tree": DecisionTreeStrategy,
    "rf": RFStrategy,
}


# ---------- Strategy: метрики ----------

class MetricStrategy(ABC):
    @abstractmethod
    def score(self, y_true, y_pred) -> float: ...


class AccuracyMetric(MetricStrategy):
    def score(self, y_true, y_pred):
        return float(accuracy_score(y_true, y_pred))


class F1MacroMetric(MetricStrategy):
    def score(self, y_true, y_pred):
        return float(f1_score(y_true, y_pred, average="macro"))


METRIC_REGISTRY: dict[str, type[MetricStrategy]] = {
    "accuracy": AccuracyMetric,
    "f1_macro": F1MacroMetric,
}


# ---------- Валидация данных ----------

def validate_data(X: np.ndarray, y: np.ndarray) -> None:
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y length mismatch")
    if X.shape[0] < 10:
        raise ValueError("Dataset too small (<10 rows)")
    if np.isnan(X).any():
        raise ValueError("X contains NaN")
    if len(np.unique(y)) < 2:
        raise ValueError("Need at least 2 classes")


# ---------- Template Method: каркас pipeline ----------

class Pipeline(ABC):
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def run(self) -> dict:
        X, y = self.load_data()
        validate_data(X, y)
        X_train, X_test, y_train, y_test = self.split(X, y)

        # Инвариант: fit только на train, test не влияет на преобразования
        pre = self.build_preprocessor()
        X_train_t = pre.fit_transform(X_train)
        X_test_t = pre.transform(X_test)

        model = self.build_model()
        model.fit(X_train_t, y_train)
        y_pred = model.predict(X_test_t)

        return {
            "configuration": asdict(self.config),
            "model": type(model).__name__,
            "metric": self.config.metric,
            "metric_value": round(self.build_metric().score(y_test, y_pred), 4),
            "status": "ok",
        }

    @abstractmethod
    def load_data(self): ...

    def split(self, X, y):
        return train_test_split(
            X, y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )

    def build_preprocessor(self):
        return StandardScaler()

    def build_model(self):
        if self.config.model not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model '{self.config.model}'. "
                f"Available: {sorted(MODEL_REGISTRY)}"
            )
        return MODEL_REGISTRY[self.config.model]().build()

    def build_metric(self):
        if self.config.metric not in METRIC_REGISTRY:
            raise ValueError(
                f"Unknown metric '{self.config.metric}'. "
                f"Available: {sorted(METRIC_REGISTRY)}"
            )
        return METRIC_REGISTRY[self.config.metric]()


class IrisPipeline(Pipeline):
    def load_data(self):
        data = load_iris()
        return data.data, data.target


# ---------- CLI ----------

def format_report(report: dict) -> str:
    lines = [
        "=== ML experiment report ===",
        f"status       : {report['status']}",
    ]
    if report["status"] == "ok":
        lines += [
            f"dataset      : {report['configuration']['dataset']}",
            f"model        : {report['model']}",
            f"metric       : {report['metric']}",
            f"metric_value : {report['metric_value']}",
            f"test_size    : {report['configuration']['test_size']}",
            f"random_state : {report['configuration']['random_state']}",
        ]
    else:
        lines.append(f"error        : {report.get('error', 'unknown')}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Iris classification ML experiment")
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_REGISTRY),
        default="logreg",
        help="Выбор модели через Strategy",
    )
    parser.add_argument(
        "--metric",
        choices=tuple(METRIC_REGISTRY),
        default="accuracy",
        help="Выбор метрики через Strategy",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", "--seed", dest="random_state", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts/report.json"))
    args = parser.parse_args(argv)

    config = ExperimentConfig(
        model=args.model,
        metric=args.metric,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    try:
        report = IrisPipeline(config).run()
        exit_code = 0
    except ValueError as exc:
        report = {
            "status": "failed",
            "configuration": {"dataset": "iris", **asdict(config)},
            "error": str(exc),
        }
        exit_code = 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(format_report(report), end="")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
