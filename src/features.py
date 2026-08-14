"""Bank Marketing veri seti için öznitelik mühendisliği bileşenleri."""

from collections.abc import Iterable

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


REQUIRED_COLUMNS = {
    "age",
    "balance",
    "housing",
    "loan",
    "day_of_week",
    "duration",
    "campaign",
    "pdays",
    "previous",
}


class BankMarketingFeatureEngineer(TransformerMixin, BaseEstimator):
    """İş anlamlı öznitelikler üretir ve görüşme sonrası bilgiyi çıkarır.

    Üretilen öznitelikler:
        - ``was_previously_contacted``: Önceki kampanyada temas var mı?
        - ``total_contacts``: Mevcut ve önceki kampanyalardaki temas toplamı.
        - ``has_any_loan``: Konut veya ihtiyaç kredisi bulunuyor mu?

    Ayrıca 1-31 aralığındaki hatalı ``day_of_week`` adını
    ``contact_day_of_month`` olarak düzeltir ve veri sızıntısına yol açan
    ``duration`` sütununu kaldırır.
    """

    def fit(self, X: pd.DataFrame, y: Iterable[object] | None = None):
        """Gerekli sütunların varlığını kontrol et."""
        self._validate_input(X)
        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Yeni öznitelikleri ekle ve sızıntı sütununu kaldır."""
        self._validate_input(X)
        transformed = X.copy()

        transformed["was_previously_contacted"] = (
            transformed["pdays"].ne(-1).astype("int8")
        )
        transformed["total_contacts"] = (
            transformed["campaign"] + transformed["previous"]
        )
        transformed["has_any_loan"] = (
            transformed["housing"].eq("yes") | transformed["loan"].eq("yes")
        ).astype("int8")

        transformed = transformed.rename(
            columns={"day_of_week": "contact_day_of_month"}
        )
        return transformed.drop(columns="duration")

    @staticmethod
    def _validate_input(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Öznitelik mühendisliği girdisi pandas DataFrame olmalıdır.")
        missing = REQUIRED_COLUMNS.difference(X.columns)
        if missing:
            raise ValueError(f"Gerekli sütunlar eksik: {sorted(missing)}")
