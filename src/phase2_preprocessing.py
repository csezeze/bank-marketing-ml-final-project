"""Bank Marketing projesinin Faz 2 ön işleme doğrulamasını çalıştırır.

Amaç:
    Veriyi stratified train/validation/test kümelerine ayırmak; yalnızca
    train kümesinde fit edilen pipeline ile eksik değer doldurma, kategorik
    encoding, sayısal ölçekleme ve öznitelik mühendisliğini doğrulamak.

Kütüphaneler:
    pathlib, numpy, pandas ve scikit-learn.

Çalıştırma:
    Proje kökünde ``python -m src.phase2_preprocessing`` komutunu kullanın.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessing import (
    build_preprocessing_pipeline,
    stratified_train_validation_test_split,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "bank_marketing.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def run_phase2() -> None:
    """Faz 2 pipeline'ını train verisinde fit et ve sonuçları raporla."""
    dataframe = pd.read_csv(DATA_PATH)
    splits = stratified_train_validation_test_split(dataframe)
    preprocessor = build_preprocessing_pipeline()

    X_train_processed = preprocessor.fit_transform(splits.X_train, splits.y_train)
    X_validation_processed = preprocessor.transform(splits.X_validation)
    X_test_processed = preprocessor.transform(splits.X_test)

    feature_names = preprocessor.named_steps[
        "column_transformer"
    ].get_feature_names_out()
    if np.isnan(X_train_processed).any():
        raise ValueError("Ön işlenmiş train verisinde eksik değer kaldı.")
    if "duration" in feature_names:
        raise ValueError("Veri sızıntısı sütunu duration pipeline çıktısında kaldı.")
    if not (
        X_train_processed.shape[1]
        == X_validation_processed.shape[1]
        == X_test_processed.shape[1]
    ):
        raise ValueError("Veri bölümlerinin dönüştürülmüş özellik sayıları eşleşmiyor.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"feature": feature_names}).to_csv(
        OUTPUT_DIR / "phase2_feature_names.csv", index=False
    )

    split_rows = []
    for name, X_part, y_part in [
        ("train", splits.X_train, splits.y_train),
        ("validation", splits.X_validation, splits.y_validation),
        ("test", splits.X_test, splits.y_test),
    ]:
        split_rows.append(
            {
                "split": name,
                "row_count": len(X_part),
                "positive_count": int(y_part.sum()),
                "positive_ratio": float(y_part.mean()),
            }
        )
    split_summary = pd.DataFrame(split_rows)
    split_summary.to_csv(OUTPUT_DIR / "phase2_split_summary.csv", index=False)

    report = "\n".join(
        [
            "BANK MARKETING — FAZ 2 ÖN İŞLEME RAPORU",
            "=" * 45,
            f"Ham özellik sayısı: {splits.X_train.shape[1]}",
            f"Dönüştürülmüş özellik sayısı: {X_train_processed.shape[1]}",
            f"Train boyutu: {X_train_processed.shape}",
            f"Validation boyutu: {X_validation_processed.shape}",
            f"Test boyutu: {X_test_processed.shape}",
            f"Dönüşüm sonrası eksik değer: {int(np.isnan(X_train_processed).sum())}",
            "",
            "Uygulanan kararlar:",
            "- duration veri sızıntısı nedeniyle çıkarıldı.",
            "- Kategorik eksikler 'unknown' kategorisiyle dolduruldu.",
            "- Sayısal eksikler train medyanıyla doldurulacak şekilde ayarlandı.",
            "- Kategorik değişkenlere one-hot encoding uygulandı.",
            "- Sayısal değişkenler RobustScaler ile ölçeklendi.",
            "- Geçerli uç değerler silinmedi; dayanıklı ölçekleme tercih edildi.",
            "- was_previously_contacted, total_contacts ve has_any_loan üretildi.",
            "- Tüm öğrenilen dönüşümler yalnızca train kümesinde fit edildi.",
        ]
    )
    (OUTPUT_DIR / "phase2_summary.txt").write_text(report, encoding="utf-8")

    print(split_summary.to_string(index=False))
    print("\n" + report)


if __name__ == "__main__":
    run_phase2()
