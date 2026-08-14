"""Bank Marketing veri seti için Faz 1 keşifsel veri analizi yapar.

Amaç:
    Veri setinin yapısını, hedef sınıf dağılımını, eksik/örtük eksik
    değerleri, tekrar eden satırları ve sayısal aykırı değerleri incelemek.

Kütüphaneler:
    pathlib, pandas, matplotlib ve seaborn.

Çalıştırma:
    Önce ``python src/download_data.py``, ardından
    ``python src/phase1_eda.py`` komutunu kullanın.
"""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "bank_marketing.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TARGET = "y"


def iqr_outlier_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Sayısal sütunlardaki IQR sınırı dışındaki gözlemleri özetle."""
    rows: list[dict[str, float | int | str]] = []
    for column in dataframe.select_dtypes(include="number").columns:
        q1 = dataframe[column].quantile(0.25)
        q3 = dataframe[column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = (dataframe[column] < lower_bound) | (
            dataframe[column] > upper_bound
        )
        rows.append(
            {
                "feature": column,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "outlier_count": int(outlier_mask.sum()),
                "outlier_ratio": float(outlier_mask.mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("outlier_ratio", ascending=False)


def create_plots(dataframe: pd.DataFrame) -> None:
    """Hedef dağılımı ve sayısal değişken kutu grafiklerini kaydet."""
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(7, 5))
    axis = sns.countplot(data=dataframe, x=TARGET, hue=TARGET, legend=False)
    axis.set(title="Vadeli Mevduat Abonelik Dağılımı", xlabel="Abonelik", ylabel="Müşteri sayısı")
    for container in axis.containers:
        axis.bar_label(container, fmt="%d")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "phase1_target_distribution.png", dpi=150)
    plt.close()

    numeric_columns = dataframe.select_dtypes(include="number").columns.tolist()
    figure, axes = plt.subplots(len(numeric_columns), 1, figsize=(10, 3 * len(numeric_columns)))
    for axis, column in zip(axes, numeric_columns, strict=True):
        sns.boxplot(data=dataframe, x=column, ax=axis)
        axis.set_title(f"{column} dağılımı ve olası aykırı değerler")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "phase1_numeric_boxplots.png", dpi=150)
    plt.close(figure)


def run_eda(data_path: Path = DATA_PATH) -> None:
    """Faz 1 incelemelerini çalıştır ve rapor dosyalarını üret."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Veri bulunamadı: {data_path}. Önce src/download_data.py çalıştırın."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataframe = pd.read_csv(data_path)

    missing_summary = pd.DataFrame(
        {
            "missing_count": dataframe.isna().sum(),
            "missing_ratio": dataframe.isna().mean(),
        }
    )
    unknown_summary = pd.DataFrame(
        {
            "unknown_count": dataframe.eq("unknown").sum(),
            "unknown_ratio": dataframe.eq("unknown").mean(),
        }
    )
    missing_summary = missing_summary.join(unknown_summary)
    outlier_summary = iqr_outlier_summary(dataframe)

    target_counts = dataframe[TARGET].value_counts()
    target_ratios = dataframe[TARGET].value_counts(normalize=True)
    duplicate_count = int(dataframe.duplicated().sum())

    missing_summary.to_csv(OUTPUT_DIR / "phase1_missing_summary.csv")
    outlier_summary.to_csv(OUTPUT_DIR / "phase1_outlier_summary.csv", index=False)
    dataframe.describe(include="all").transpose().to_csv(
        OUTPUT_DIR / "phase1_descriptive_statistics.csv"
    )
    create_plots(dataframe)

    report = [
        "BANK MARKETING — FAZ 1 VERİ İNCELEME RAPORU",
        "=" * 48,
        f"Boyut: {dataframe.shape[0]} satır, {dataframe.shape[1]} sütun",
        f"Sayısal sütun: {dataframe.select_dtypes(include='number').shape[1]}",
        f"Kategorik sütun: {dataframe.select_dtypes(exclude='number').shape[1]}",
        f"NaN olarak okunan eksik/unknown değer: {int(dataframe.isna().sum().sum())}",
        f"Metin olarak kalan 'unknown' değer: {int(dataframe.eq('unknown').sum().sum())}",
        f"Tekrar eden satır: {duplicate_count}",
        "",
        "Hedef sınıf dağılımı:",
    ]
    for label in target_counts.index:
        report.append(
            f"- {label}: {target_counts[label]} ({target_ratios[label]:.2%})"
        )
    report.extend(
        [
            "",
            "Önemli modelleme notları:",
            "- Problem ikili sınıflandırmadır.",
            "- Pozitif sınıf azınlıktadır; accuracy tek başına kullanılmamalıdır.",
            "- UCI istemcisi kaynak verideki 'unknown' değerlerini NaN olarak okur.",
            "- Eksiklik her zaman bilgi yokluğu değildir; poutcome için önceki temas yokluğu anlamına gelebilir.",
            "- pdays=-1, önceki kampanyada iletişim kurulmadığını ifade eder.",
            "- duration görüşme sonrasında oluşur ve ana modelden çıkarılmalıdır.",
            "- pdays ve previous sıfır-ağırlıklı yapıdadır; klasik IQR sonucu yanıltıcı olabilir.",
            "- IQR işaretleri otomatik silme kararı değildir; iş anlamı incelenmelidir.",
        ]
    )
    report_text = "\n".join(report)
    (OUTPUT_DIR / "phase1_summary.txt").write_text(report_text, encoding="utf-8")

    print(dataframe.head())
    print("\nVeri boyutu:", dataframe.shape)
    print("\nVeri tipleri:\n", dataframe.dtypes)
    print("\nTemel istatistikler:\n", dataframe.describe(include="all").transpose())
    print("\n" + report_text)


if __name__ == "__main__":
    run_eda()
