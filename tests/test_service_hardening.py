import numpy as np
import pytest

from app.services.oracle_service import OracleService, generate_sample_data


def test_classification_train_predict_and_probabilities():
    X, y = generate_sample_data(120, 4, "classification")
    service = OracleService("classification")
    metrics = service.train(X, y)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert len(service.predict(X[:5])) == 5
    assert service.predict_proba(X[:5]).shape == (5, 2)


def test_regression_train_predict():
    X, y = generate_sample_data(120, 4, "regression")
    service = OracleService("regression")
    metrics = service.train(X, y)
    assert metrics["rmse"] >= 0
    assert len(service.predict(X[:5])) == 5


@pytest.mark.parametrize(
    "X,y",
    [
        (np.ones((9, 2)), np.ones(9)),
        (np.array([[1.0, np.nan]] * 10), np.ones(10)),
        (np.ones((10, 2)), np.ones(9)),
        (np.ones((10, 2)), np.array([1] * 10)),
    ],
)
def test_rejects_invalid_training_data(X, y):
    service = OracleService("classification")
    with pytest.raises(ValueError):
        service.train(X, y)


def test_rejects_invalid_test_size():
    X, y = generate_sample_data(100, 3, "classification")
    with pytest.raises(ValueError):
        OracleService("classification").train(X, y, test_size=0.05)


def test_rejects_wrong_inference_shape():
    X, y = generate_sample_data(100, 3, "regression")
    service = OracleService("regression")
    service.train(X, y)
    with pytest.raises(ValueError):
        service.predict(np.ones((2, 4)))


def test_rejects_non_finite_inference():
    X, y = generate_sample_data(100, 3, "regression")
    service = OracleService("regression")
    service.train(X, y)
    with pytest.raises(ValueError):
        service.predict(np.array([[np.inf, 0, 1]]))
