"""Sınıflandırma modellerini kurma ve değerlendirme yardımcıları."""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import RANDOM_STATE, build_preprocessing_pipeline


SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def build_feature_selector() -> SelectFromModel:
    """L1 katsayılarıyla en fazla 30 öznitelik seçen bileşeni kur."""
    estimator = LogisticRegression(
        l1_ratio=1.0,
        solver="liblinear",
        C=0.1,
        class_weight="balanced",
        max_iter=2_000,
        random_state=RANDOM_STATE,
    )
    return SelectFromModel(estimator=estimator, threshold="median", max_features=30)


def baseline_models() -> Mapping[str, ClassifierMixin]:
    """Karşılaştırılacak üç farklı sınıflandırma algoritmasını döndür."""
    return {
        "logistic_regression": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2_000,
            solver="liblinear",
            random_state=RANDOM_STATE,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=1,
            random_state=RANDOM_STATE,
        ),
    }


def build_model_pipeline(classifier: ClassifierMixin) -> Pipeline:
    """Ön işleme, öznitelik seçimi ve modeli tek pipeline içinde birleştir."""
    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessing_pipeline()),
            ("feature_selection", build_feature_selector()),
            ("classifier", classifier),
        ]
    )


def positive_class_scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Pozitif sınıf için olasılık veya karar skoru üret."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def classification_metrics(
    y_true: pd.Series, y_pred: np.ndarray, y_score: np.ndarray
) -> dict[str, float]:
    """Ödev ve dengesiz sınıf yapısı için gereken metrikleri hesapla."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
    }


def compare_baseline_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Pipeline]]:
    """Çapraz doğrulama yap, modelleri fit et ve validation'da karşılaştır."""
    cross_validator = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    cross_validation_rows: list[dict[str, float | str]] = []
    validation_rows: list[dict[str, float | int | str]] = []
    fitted_models: dict[str, Pipeline] = {}

    for model_name, classifier in baseline_models().items():
        pipeline = build_model_pipeline(classifier)
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            scoring=SCORING,
            cv=cross_validator,
            n_jobs=1,
            return_train_score=False,
        )
        cross_validation_rows.append(
            {
                "model": model_name,
                **{
                    f"cv_{metric}_mean": float(scores[f"test_{metric}"].mean())
                    for metric in SCORING
                },
                **{
                    f"cv_{metric}_std": float(scores[f"test_{metric}"].std())
                    for metric in SCORING
                },
            }
        )

        pipeline.fit(X_train, y_train)
        validation_predictions = pipeline.predict(X_validation)
        validation_scores = positive_class_scores(pipeline, X_validation)
        selector = pipeline.named_steps["feature_selection"]
        metrics = classification_metrics(
            y_validation, validation_predictions, validation_scores
        )
        validation_rows.append(
            {
                "model": model_name,
                **metrics,
                "selected_feature_count": int(selector.get_support().sum()),
            }
        )
        fitted_models[model_name] = pipeline

    cross_validation_results = pd.DataFrame(cross_validation_rows).sort_values(
        "cv_pr_auc_mean", ascending=False
    )
    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["pr_auc", "f1"], ascending=False
    )
    return cross_validation_results, validation_results, fitted_models


def selected_feature_names(model: Pipeline) -> np.ndarray:
    """Fit edilmiş model pipeline'ında seçilen öznitelik adlarını döndür."""
    preprocessing = model.named_steps["preprocessing"]
    column_transformer = preprocessing.named_steps["column_transformer"]
    all_feature_names = column_transformer.get_feature_names_out()
    support = model.named_steps["feature_selection"].get_support()
    return all_feature_names[support]
