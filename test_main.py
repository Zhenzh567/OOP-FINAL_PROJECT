import json
import numpy as np
import pytest

import main
from main import (
    MODEL_REGISTRY,
    ExperimentConfig,
    IrisPipeline,
    validate_data,
)


# ---------- Данные ----------

def test_iris_loads_and_validates():
    X, y = IrisPipeline(ExperimentConfig()).load_data()
    assert X.shape == (150, 4)
    assert len(np.unique(y)) == 3
    validate_data(X, y)


def test_validate_rejects_nan():
    X = np.array([[1.0, 2.0], [np.nan, 3.0]] * 10)
    y = np.array([0, 1] * 10)
    with pytest.raises(ValueError, match="NaN"):
        validate_data(X, y)


def test_validate_rejects_single_class():
    X = np.zeros((20, 2))
    y = np.zeros(20, dtype=int)
    with pytest.raises(ValueError, match="2 classes"):
        validate_data(X, y)


def test_validate_rejects_too_small():
    X = np.zeros((5, 2))
    y = np.array([0, 1, 0, 1, 0])
    with pytest.raises(ValueError, match="too small"):
        validate_data(X, y)


# ---------- Pipeline end-to-end ----------

def test_pipeline_end_to_end():
    report = IrisPipeline(ExperimentConfig()).run()
    assert report["status"] == "ok"
    assert report["model"] == "LogisticRegression"
    assert report["metric"] == "accuracy"
    assert 0.0 <= report["metric_value"] <= 1.0


def test_pipeline_rf_f1():
    report = IrisPipeline(ExperimentConfig(model="rf", metric="f1_macro")).run()
    assert report["model"] == "RandomForestClassifier"
    assert report["metric"] == "f1_macro"
    assert 0.0 <= report["metric_value"] <= 1.0


def test_pipeline_decision_tree():
    report = IrisPipeline(ExperimentConfig(model="decision_tree")).run()
    assert report["model"] == "DecisionTreeClassifier"


# ---------- Воспроизводимость ----------

def test_reproducible():
    r1 = IrisPipeline(ExperimentConfig()).run()
    r2 = IrisPipeline(ExperimentConfig()).run()
    assert r1["metric_value"] == r2["metric_value"]


def test_split_reproducible():
    cfg = ExperimentConfig()
    p = IrisPipeline(cfg)
    X, y = p.load_data()
    a = p.split(X, y)
    b = p.split(X, y)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


# ---------- Отсутствие утечки test -> train ----------

def test_scaler_fit_only_on_train():
    X_train = np.array([[0.0], [2.0]])
    X_test = np.array([[1000.0], [2000.0]])
    pre = IrisPipeline(ExperimentConfig()).build_preprocessor()
    pre.fit(X_train)
    mean_before = pre.mean_.copy()
    pre.transform(X_test)
    assert np.allclose(pre.mean_, mean_before)
    assert pre.mean_[0] == pytest.approx(1.0)


def test_pipeline_fit_not_see_test(monkeypatch):
    """Шпион: убеждаемся, что scaler.fit получил ровно train-часть."""
    pipeline = IrisPipeline(ExperimentConfig())
    X, y = pipeline.load_data()
    X_train, _, _, _ = pipeline.split(X, y)

    fitted_shapes: list[tuple] = []

    class SpyScaler:
        def fit_transform(self, X_):
            fitted_shapes.append(X_.shape)
            return X_
        def transform(self, X_):
            return X_

    monkeypatch.setattr(pipeline, "build_preprocessor", lambda: SpyScaler())
    pipeline.run()
    assert fitted_shapes == [X_train.shape]


# ---------- Ошибки конфигурации ----------

def test_unknown_model_error():
    with pytest.raises(ValueError, match="Unknown model"):
        IrisPipeline(ExperimentConfig(model="nope")).run()


def test_unknown_metric_error():
    with pytest.raises(ValueError, match="Unknown metric"):
        IrisPipeline(ExperimentConfig(metric="nope")).run()


# ---------- CLI ----------

def test_cli_ok(tmp_path):
    out = tmp_path / "report.json"
    code = main.main(["--model", "logreg", "--output", str(out)])
    assert code == 0
    data = json.loads(out.read_text())
    assert data["status"] == "ok"


def test_cli_failed_returns_nonzero(tmp_path, monkeypatch):
    """ValueError внутри pipeline -> status=failed и код возврата 1."""
    monkeypatch.setitem(
        MODEL_REGISTRY,
        "broken",
        type(
            "Broken",
            (main.ModelStrategy,),
            {"build": lambda self: (_ for _ in ()).throw(ValueError("boom"))},
        ),
    )
    out = tmp_path / "report.json"
    code = main.main(["--model", "broken", "--output", str(out)])
    assert code == 1
    data = json.loads(out.read_text())
    assert data["status"] == "failed"
    assert "boom" in data["error"]


# ---------- Расширяемость Strategy ----------

def test_registry_swap_without_pipeline_change():
    from sklearn.dummy import DummyClassifier

    class DummyStrategy(main.ModelStrategy):
        def build(self):
            return DummyClassifier(strategy="most_frequent")

    MODEL_REGISTRY["dummy"] = DummyStrategy
    try:
        report = IrisPipeline(ExperimentConfig(model="dummy")).run()
        assert report["model"] == "DummyClassifier"
    finally:
        MODEL_REGISTRY.pop("dummy", None)
