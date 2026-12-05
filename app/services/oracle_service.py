from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from app.models.model_loader import ModelLoader


class OracleService:
    """Treina e serve modelos tabulares com validação básica e explicações SHAP."""

    def __init__(self, model_type: str = "classification", random_state: int = 42):
        if model_type not in {"classification", "regression"}:
            raise ValueError("model_type deve ser 'classification' ou 'regression'")
        self.model_type = model_type
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.feature_names: list[str] | None = None
        self.model: Any = None
        self.is_trained = False
        self.training_metrics: dict[str, float] = {}
        self.explainer: Any = None
        self._init_model()

    def _init_model(self) -> None:
        common = {
            "n_estimators": 100,
            "max_depth": 15,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "random_state": self.random_state,
            "n_jobs": -1,
        }
        if self.model_type == "classification":
            self.model = RandomForestClassifier(**common)
        else:
            self.model = RandomForestRegressor(**common)

    @staticmethod
    def _validate_xy(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[0] < 10 or X.shape[1] < 1:
            raise ValueError("X deve ser uma matriz 2D com ao menos 10 linhas e 1 coluna")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y deve ser um vetor 1D com o mesmo número de linhas de X")
        if not np.isfinite(X).all():
            raise ValueError("X contém valores NaN ou infinitos")
        if not np.isfinite(y.astype(float)).all():
            raise ValueError("y contém valores NaN ou infinitos")
        return X, y

    def train(
        self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2
    ) -> dict[str, float]:
        X, y = self._validate_xy(X, y)
        if self.feature_names is None:
            self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        elif len(self.feature_names) != X.shape[1]:
            raise ValueError("feature_names deve ter a mesma quantidade de colunas de X")
        if not 0.1 <= float(test_size) <= 0.5:
            raise ValueError("test_size deve estar entre 0.1 e 0.5")
        if self.model_type == "classification" and np.unique(y).size < 2:
            raise ValueError("classificação exige ao menos duas classes")

        stratify = y if self.model_type == "classification" else None
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=self.random_state,
                stratify=stratify,
            )
        except ValueError as exc:
            raise ValueError(f"Não foi possível separar treino e teste: {exc}") from exc

        # Ajustar o scaler somente no conjunto de treino evita vazamento de dados.
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = (
            RandomForestClassifier(
                n_estimators=100, max_depth=15, min_samples_split=5,
                min_samples_leaf=2, random_state=self.random_state, n_jobs=-1
            )
            if self.model_type == "classification"
            else RandomForestRegressor(
                n_estimators=100, max_depth=15, min_samples_split=5,
                min_samples_leaf=2, random_state=self.random_state, n_jobs=-1
            )
        )
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)

        if self.model_type == "classification":
            metrics = {
                "accuracy": float(accuracy_score(y_test, predictions)),
                "precision": float(precision_score(
                    y_test, predictions, average="weighted", zero_division=0
                )),
                "recall": float(recall_score(
                    y_test, predictions, average="weighted", zero_division=0
                )),
                "f1_score": float(f1_score(
                    y_test, predictions, average="weighted", zero_division=0
                )),
            }
        else:
            mse = mean_squared_error(y_test, predictions)
            metrics = {
                "mse": float(mse),
                "rmse": float(np.sqrt(mse)),
                "mae": float(mean_absolute_error(y_test, predictions)),
                "r2_score": float(r2_score(y_test, predictions)),
            }

        metrics.update({
            "test_samples": int(len(y_test)),
            "train_samples": int(len(y_train)),
        })

        # SHAP é complementar: uma falha no explicador não deve invalidar o treino.
        try:
            explainer = shap.TreeExplainer(model)
        except Exception as exc:  # SHAP/model compatibility can vary by version.
            warnings.warn(f"Modelo treinado, mas SHAP indisponível: {exc}", RuntimeWarning)
            explainer = None

        self.scaler = scaler
        self.model = model
        self.explainer = explainer
        self.is_trained = True
        self.training_metrics = metrics
        return metrics

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("Modelo não treinado.")
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != getattr(self.scaler, "n_features_in_", -1):
            raise ValueError("X deve ser uma matriz 2D com a quantidade de features usada no treino")
        if not np.isfinite(values).all():
            raise ValueError("X contém valores NaN ou infinitos")
        return self.scaler.transform(values)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self._transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_type != "classification":
            raise ValueError("Disponível apenas para classificação.")
        return self.model.predict_proba(self._transform(X))

    def explain_prediction(self, X: np.ndarray, sample_idx: int = 0) -> dict[str, Any]:
        transformed = self._transform(X)
        if not isinstance(sample_idx, int) or not 0 <= sample_idx < len(transformed):
            raise ValueError("sample_idx fora dos limites da amostra")
        if self.explainer is None:
            raise RuntimeError("Explicador SHAP indisponível para este modelo/ambiente.")

        sample = transformed[sample_idx:sample_idx + 1]
        prediction = self.model.predict(sample)[0]
        shap_values = self.explainer.shap_values(sample)

        if self.model_type == "classification":
            classes = list(self.model.classes_)
            class_index = classes.index(prediction)
            probabilities = self.model.predict_proba(sample)[0]
            confidence = float(np.max(probabilities))
            if isinstance(shap_values, list):
                current_shap = np.asarray(shap_values[class_index])[0]
            else:
                values = np.asarray(shap_values)
                if values.ndim == 3:
                    # SHAP versions may expose (samples, features, classes) or
                    # (samples, classes, features); identify the feature axis.
                    current_shap = (
                        values[0, :, class_index]
                        if values.shape[1] == sample.shape[1]
                        else values[0, class_index, :]
                    )
                else:
                    current_shap = values[0]
            expected = np.asarray(self.explainer.expected_value)
            base_value = float(expected[class_index]) if expected.ndim else float(expected)
        else:
            confidence = None
            current_shap = np.asarray(shap_values)[0]
            expected = np.asarray(self.explainer.expected_value)
            base_value = float(expected.reshape(-1)[0])

        names = self.feature_names or [f"feature_{i}" for i in range(sample.shape[1])]
        impacts = {
            name: {
                "shap_value": float(current_shap[i]),
                "feature_value": float(sample[0, i]),
            }
            for i, name in enumerate(names)
        }
        top = dict(sorted(
            impacts.items(),
            key=lambda item: abs(item[1]["shap_value"]),
            reverse=True,
        )[:5])
        return {
            "prediction": prediction.item() if hasattr(prediction, "item") else prediction,
            "confidence": confidence,
            "top_impact_features": top,
            "base_value": base_value,
            "model_type": self.model_type,
            "explanation_method": "SHAP TreeExplainer",
            "warning": "Atribuição explicativa não demonstra causalidade.",
        }

    def get_feature_importance(self, top_n: int = 10) -> dict[str, float]:
        if not self.is_trained:
            raise RuntimeError("Modelo não treinado.")
        if top_n < 1:
            raise ValueError("top_n deve ser positivo")
        importances = self.model.feature_importances_
        names = self.feature_names or [
            f"feature_{i}" for i in range(len(importances))
        ]
        indices = np.argsort(importances)[::-1][:top_n]
        return {names[i]: float(importances[i]) for i in indices}

    def save(self, filepath: str | Path) -> None:
        if not self.is_trained:
            raise RuntimeError("Não é possível salvar um modelo ainda não treinado.")
        data = {
            "model": self.model,
            "scaler": self.scaler,
            "model_type": self.model_type,
            "feature_names": self.feature_names,
            "training_metrics": self.training_metrics,
            "explainer": self.explainer,
        }
        ModelLoader.save_model(data, str(filepath))

    def load(self, filepath: str | Path) -> bool:
        try:
            data = ModelLoader.load_model(str(filepath))
            if not isinstance(data, dict):
                return False
            required = {"model", "scaler", "model_type"}
            if not required.issubset(data):
                raise ValueError("Artefato de modelo incompleto")
            if data["model_type"] not in {"classification", "regression"}:
                raise ValueError("Tipo de modelo inválido no artefato")
            self.model = data["model"]
            self.scaler = data["scaler"]
            self.model_type = data["model_type"]
            self.feature_names = data.get("feature_names")
            self.training_metrics = data.get("training_metrics", {})
            self.explainer = data.get("explainer")
            self.is_trained = True
            return True
        except (OSError, EOFError, ImportError, ModuleNotFoundError, AttributeError, ValueError, KeyError) as exc:
            warnings.warn(
                f"Modelo salvo em {str(filepath)!r} não pôde ser carregado ({exc}). "
                "O serviço iniciará sem modelo treinado.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._init_model()
            self.is_trained = False
            self.explainer = None
            return False


def generate_sample_data(
    n_samples: int = 1000,
    n_features: int = 10,
    task: str = "classification",
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(n_samples, int) or n_samples < 10:
        raise ValueError("n_samples deve ser inteiro e >= 10")
    min_features = 2 if task == "classification" else 3
    if not isinstance(n_features, int) or n_features < min_features:
        raise ValueError(f"n_features deve ser inteiro e >= {min_features} para {task}")
    if task not in {"classification", "regression"}:
        raise ValueError("task deve ser 'classification' ou 'regression'")
    rng = np.random.default_rng(42)
    X = rng.standard_normal((n_samples, n_features))
    if task == "classification":
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
    else:
        y = X[:, 0] * 2 + X[:, 1] * 3 - X[:, 2] + rng.normal(
            0, 0.1, size=n_samples
        )
    return X, y
