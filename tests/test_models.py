import numpy as np
import pandas as pd
import pytest

import compare_models
from src import data_loader
from src.models import (
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES, make_models, make_preprocessor
)


@pytest.fixture
def patients():
    """120 made-up patients; higher oldpeak makes disease more likely."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({name: rng.normal(size=120) for name in NUMERICAL_FEATURES})
    for name in CATEGORICAL_FEATURES:
        X[name] = rng.integers(0, 3, size=120).astype(float)
    y = pd.Series((X["oldpeak"] + rng.normal(size=120) > 0).astype(int))
    X.loc[0, "ca"] = np.nan
    X.loc[1, "age"] = np.nan
    return X, y


def test_preprocessor_leaves_no_missing_values(patients):
    X, _ = patients
    assert not np.isnan(make_preprocessor().fit_transform(X)).any()


def test_preprocessor_accepts_a_category_it_has_not_seen(patients):
    X, _ = patients
    preprocessor = make_preprocessor().fit(X)
    new_patient = X.iloc[[5]].assign(cp=99.0)
    encoded = preprocessor.transform(new_patient)
    names = preprocessor.get_feature_names_out()
    cp_columns = [i for i, name in enumerate(names) if name.startswith("cat__cp_")]
    assert (encoded[0, cp_columns] == 0).all()


def test_any_severity_above_zero_counts_as_disease(monkeypatch):
    class FakeDataset:
        class data:
            features = pd.DataFrame({"age": [50, 51, 52, 53, 54]})
            targets = pd.DataFrame({"num": [0, 1, 2, 3, 4]})

    monkeypatch.setattr(data_loader, "fetch_ucirepo", lambda id: FakeDataset)
    _, y = data_loader.load_heart_disease_data()
    assert y.tolist() == [0, 1, 1, 1, 1]


def test_whole_comparison_runs(patients, monkeypatch, capsys):
    monkeypatch.setattr(compare_models, "load_heart_disease_data", lambda: patients)
    monkeypatch.setattr(compare_models, "make_models", lambda: make_models(n_iter=2))
    compare_models.main()
    output = capsys.readouterr().out
    assert "Majority baseline" in output
    assert "vs Logistic regression" in output
