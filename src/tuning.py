"""Random Forest hiperparametre arama yardımcıları."""

from collections.abc import Mapping, Sequence

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from .modeling import build_model_pipeline
from .preprocessing import RANDOM_STATE


SELECTED_RANDOM_FOREST_PARAMS = {
    "n_estimators": 250,
    "min_samples_split": 10,
    "min_samples_leaf": 8,
    "max_features": "log2",
    "max_depth": 16,
    "class_weight": "balanced_subsample",
}


def random_forest_parameter_distributions() -> Mapping[str, Sequence[object]]:
    """Random Forest için sınırlı ve yorumlanabilir arama uzayını döndür."""
    return {
        "classifier__n_estimators": [150, 250, 400, 600],
        "classifier__max_depth": [None, 8, 12, 16, 24],
        "classifier__min_samples_split": [2, 5, 10, 20],
        "classifier__min_samples_leaf": [1, 2, 4, 8],
        "classifier__max_features": ["sqrt", "log2", 0.5, 0.75],
        "classifier__class_weight": ["balanced", "balanced_subsample"],
    }


def build_random_forest_search(
    n_iter: int = 15,
    cv_splits: int = 3,
) -> RandomizedSearchCV:
    """Train verisinde PR-AUC optimize eden RandomizedSearchCV kur."""
    classifier = RandomForestClassifier(
        n_jobs=1,
        random_state=RANDOM_STATE,
    )
    pipeline = build_model_pipeline(classifier)
    cross_validator = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    return RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=random_forest_parameter_distributions(),
        n_iter=n_iter,
        scoring="average_precision",
        n_jobs=1,
        cv=cross_validator,
        refit=True,
        return_train_score=True,
        random_state=RANDOM_STATE,
        verbose=1,
    )


def build_tuned_random_forest_pipeline():
    """Faz 4'te seçilen parametrelerle kilitlenmiş model pipeline'ını kur."""
    classifier = RandomForestClassifier(
        **SELECTED_RANDOM_FOREST_PARAMS,
        n_jobs=1,
        random_state=RANDOM_STATE,
    )
    return build_model_pipeline(classifier)
