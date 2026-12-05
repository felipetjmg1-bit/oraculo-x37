from flask import Blueprint, jsonify, request
import numpy as np

from app.core.config import settings
from app.services.oracle_service import OracleService, generate_sample_data

api_bp = Blueprint("api", __name__)

# Instâncias globais, carregadas de forma independente.
oracle_clf = OracleService(model_type="classification")
oracle_reg = OracleService(model_type="regression")

oracle_clf.load(settings.DEFAULT_CLF_MODEL_PATH)
oracle_reg.load(settings.DEFAULT_REG_MODEL_PATH)


def _json_body():
    """Return a validated JSON object or a Flask error response."""
    if not request.is_json:
        return None, (
            jsonify({
                "status": "error",
                "message": "Content-Type deve ser application/json",
            }),
            415,
        )
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return None, (
            jsonify({
                "status": "error",
                "message": "Corpo JSON deve ser um objeto",
            }),
            400,
        )
    return data, None


def _numeric_matrix(data):
    """Validate a non-empty, finite, two-dimensional numeric matrix."""
    if not isinstance(data, list) or not data:
        raise ValueError("data deve ser uma matriz não vazia")
    try:
        matrix = np.asarray(data, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("data deve conter somente números") from exc
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError(
            "data deve ser uma matriz 2D com valores numéricos finitos"
        )
    return matrix


def _training_parameters(data, task):
    """Validate synthetic-data generation and split parameters."""
    n_samples = data.get("n_samples", 1000)
    n_features = data.get("n_features", 10)
    test_size = data.get("test_size", 0.2)
    X, y = generate_sample_data(
        n_samples,
        n_features,
        task=task,
    )
    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, (int, float))
        or not 0.1 <= float(test_size) <= 0.5
    ):
        raise ValueError("test_size deve estar entre 0.1 e 0.5")
    return X, y, n_features, float(test_size)


@api_bp.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "message": f"{settings.PROJECT_NAME} API operacional",
        "version": settings.VERSION,
        "models": {
            "classification": (
                "ready" if oracle_clf.is_trained else "not_trained"
            ),
            "regression": (
                "ready" if oracle_reg.is_trained else "not_trained"
            ),
        },
    }), 200


@api_bp.route("/classification/train", methods=["POST"])
def train_classification():
    try:
        data, error = _json_body()
        if error:
            return error
        X, y, n_features, test_size = _training_parameters(
            data, "classification"
        )
        oracle_clf.feature_names = [
            f"Feature_{i}" for i in range(n_features)
        ]
        metrics = oracle_clf.train(X, y, test_size=test_size)
        oracle_clf.save(settings.DEFAULT_CLF_MODEL_PATH)
        return jsonify({"status": "success", "metrics": metrics}), 200
    except (TypeError, ValueError, RuntimeError) as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@api_bp.route("/regression/train", methods=["POST"])
def train_regression():
    try:
        data, error = _json_body()
        if error:
            return error
        X, y, n_features, test_size = _training_parameters(
            data, "regression"
        )
        oracle_reg.feature_names = [
            f"Feature_{i}" for i in range(n_features)
        ]
        metrics = oracle_reg.train(X, y, test_size=test_size)
        oracle_reg.save(settings.DEFAULT_REG_MODEL_PATH)
        return jsonify({"status": "success", "metrics": metrics}), 200
    except (TypeError, ValueError, RuntimeError) as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@api_bp.route("/classification/predict", methods=["POST"])
def predict_classification():
    try:
        if not oracle_clf.is_trained:
            return jsonify({
                "status": "error",
                "message": "Modelo não treinado",
            }), 400
        data, error = _json_body()
        if error:
            return error
        X = _numeric_matrix(data.get("data"))
        predictions = oracle_clf.predict(X)
        probabilities = oracle_clf.predict_proba(X)
        return jsonify({
            "status": "success",
            "predictions": predictions.tolist(),
            "probabilities": probabilities.tolist(),
        }), 200
    except (TypeError, ValueError, RuntimeError) as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@api_bp.route("/regression/predict", methods=["POST"])
def predict_regression():
    try:
        if not oracle_reg.is_trained:
            return jsonify({
                "status": "error",
                "message": "Modelo não treinado",
            }), 400
        data, error = _json_body()
        if error:
            return error
        X = _numeric_matrix(data.get("data"))
        predictions = oracle_reg.predict(X)
        return jsonify({
            "status": "success",
            "predictions": predictions.tolist(),
        }), 200
    except (TypeError, ValueError, RuntimeError) as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@api_bp.route("/classification/explain", methods=["POST"])
def explain_classification():
    try:
        if not oracle_clf.is_trained:
            return jsonify({
                "status": "error",
                "message": "Modelo não treinado",
            }), 400
        data, error = _json_body()
        if error:
            return error
        X = _numeric_matrix(data.get("data"))
        sample_idx = data.get("sample_idx", 0)
        if type(sample_idx) is not int:
            raise ValueError("sample_idx deve ser inteiro")
        explanation = oracle_clf.explain_prediction(
            X,
            sample_idx=sample_idx,
        )
        return jsonify({
            "status": "success",
            "explanation": explanation,
        }), 200
    except (TypeError, ValueError, RuntimeError) as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
