"""Veri ayrımı ve sızıntısız ön işleme pipeline'ı."""

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.model_selection import train_test_split

from .features import BankMarketingFeatureEngineer


RANDOM_STATE = 42
TARGET_COLUMN = "y"

NUMERIC_FEATURES = [
    "age",
    "balance",
    "contact_day_of_month",
    "campaign",
    "pdays",
    "previous",
    "was_previously_contacted",
    "total_contacts",
    "has_any_loan",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]


@dataclass(frozen=True)
class DataSplits:
    """Train, validation ve test bölümlerini birlikte taşır."""

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series


def stratified_train_validation_test_split(
    dataframe: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    random_state: int = RANDOM_STATE,
) -> DataSplits:
    """Veriyi hedef oranını koruyarak %60/%20/%20 ayır."""
    X = dataframe.drop(columns=target_column)
    y = dataframe[target_column].map({"no": 0, "yes": 1})
    if y.isna().any():
        raise ValueError("Hedef değişkende 'yes'/'no' dışında değer bulundu.")
    y = y.astype("int8")

    X_train, X_temporary, y_train, y_temporary = train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=random_state,
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temporary,
        y_temporary,
        test_size=0.50,
        stratify=y_temporary,
        random_state=random_state,
    )
    return DataSplits(
        X_train=X_train,
        X_validation=X_validation,
        X_test=X_test,
        y_train=y_train,
        y_validation=y_validation,
        y_test=y_test,
    )


def build_preprocessing_pipeline() -> Pipeline:
    """Öznitelik mühendisliği, imputing, encoding ve scaling pipeline'ı kur."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value="unknown"),
            ),
            (
                "one_hot_encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    column_transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("feature_engineering", BankMarketingFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )
