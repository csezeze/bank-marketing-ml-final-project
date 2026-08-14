"""UCI Bank Marketing veri setini indirir ve yerel CSV olarak kaydeder.

Amaç:
    Final projesinde kullanılacak UCI Bank Marketing veri setini güvenilir
    kaynaktan almak, temel şema kontrollerini yapmak ve ``data`` klasörüne
    tekrar üretilebilir biçimde kaydetmek.

Kütüphaneler:
    pathlib, pandas ve ucimlrepo.

Çalıştırma:
    Proje kökünde ``python src/download_data.py`` komutunu kullanın.
"""

from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "bank_marketing.csv"
DATASET_ID = 222
EXPECTED_FEATURES = {
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day_of_week",
    "month",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
}


def download_dataset(output_path: Path = DATA_PATH) -> Path:
    """Veri setini indir, şemasını doğrula ve CSV olarak kaydet."""
    dataset = fetch_ucirepo(id=DATASET_ID)
    features = dataset.data.features.copy()
    target = dataset.data.targets.copy()

    missing_features = EXPECTED_FEATURES.difference(features.columns)
    if missing_features:
        raise ValueError(f"Beklenen özellikler bulunamadı: {sorted(missing_features)}")
    if "y" not in target.columns:
        raise ValueError("Hedef değişken 'y' bulunamadı.")

    dataframe = pd.concat([features, target[["y"]]], axis=1)
    if len(dataframe) < 200:
        raise ValueError("Veri seti ödev için gereken en az 200 satırı karşılamıyor.")
    if not set(dataframe["y"].dropna().unique()).issubset({"yes", "no"}):
        raise ValueError("Hedef değişkende beklenmeyen sınıf değerleri var.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False)

    print(f"Veri kaydedildi: {output_path}")
    print(f"Boyut: {dataframe.shape[0]} satır, {dataframe.shape[1]} sütun")
    print(f"Hedef dağılımı: {dataframe['y'].value_counts().to_dict()}")
    return output_path


if __name__ == "__main__":
    download_dataset()
