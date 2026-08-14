"""Faz 3 model eğitimi ve validation karşılaştırmasını çalıştırır.

Amaç:
    Üç sınıflandırma algoritmasını aynı ön işleme ve L1 tabanlı öznitelik
    seçimi pipeline'ında, 5 katlı stratified çapraz doğrulama ve bağımsız
    validation kümesiyle karşılaştırmak. Test kümesi bu fazda kullanılmaz.

Kütüphaneler:
    pathlib, pandas, matplotlib, seaborn ve scikit-learn.

Çalıştırma:
    Proje kökünde ``python -m src.phase3_model_comparison`` komutunu kullanın.
"""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .modeling import compare_baseline_models, selected_feature_names
from .preprocessing import stratified_train_validation_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "bank_marketing.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def create_comparison_plot(validation_results: pd.DataFrame) -> None:
    """Validation metriklerini karşılaştıran grafiği kaydet."""
    plot_data = validation_results.melt(
        id_vars="model",
        value_vars=["precision", "recall", "f1", "roc_auc", "pr_auc"],
        var_name="metric",
        value_name="score",
    )
    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(11, 6))
    sns.barplot(data=plot_data, x="metric", y="score", hue="model", ax=axis)
    axis.set(
        title="Modellerin Validation Performansı",
        xlabel="Metrik",
        ylabel="Skor",
        ylim=(0, 1),
    )
    axis.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "phase3_validation_comparison.png", dpi=150)
    plt.close(figure)


def run_phase3() -> None:
    """Model karşılaştırmasını çalıştır ve Faz 3 çıktılarını üret."""
    dataframe = pd.read_csv(DATA_PATH)
    splits = stratified_train_validation_test_split(dataframe)

    cv_results, validation_results, fitted_models = compare_baseline_models(
        splits.X_train,
        splits.y_train,
        splits.X_validation,
        splits.y_validation,
    )
    best_model_name = validation_results.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    selected_features = selected_feature_names(best_model)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv_results.to_csv(OUTPUT_DIR / "phase3_cross_validation_results.csv", index=False)
    validation_results.to_csv(
        OUTPUT_DIR / "phase3_validation_results.csv", index=False
    )
    pd.DataFrame({"selected_feature": selected_features}).to_csv(
        OUTPUT_DIR / "phase3_selected_features.csv", index=False
    )
    create_comparison_plot(validation_results)

    best_row = validation_results.iloc[0]
    report = "\n".join(
        [
            "BANK MARKETING — FAZ 3 MODEL KARŞILAŞTIRMA RAPORU",
            "=" * 53,
            "Birincil seçim metriği: validation PR-AUC",
            f"En iyi baseline model: {best_model_name}",
            f"Validation accuracy: {best_row['accuracy']:.4f}",
            f"Validation precision: {best_row['precision']:.4f}",
            f"Validation recall: {best_row['recall']:.4f}",
            f"Validation F1: {best_row['f1']:.4f}",
            f"Validation ROC-AUC: {best_row['roc_auc']:.4f}",
            f"Validation PR-AUC: {best_row['pr_auc']:.4f}",
            f"Seçilen öznitelik sayısı: {int(best_row['selected_feature_count'])}",
            "",
            "Yöntem notları:",
            "- Test kümesi model seçimi sırasında kullanılmadı.",
            "- 5 katlı StratifiedKFold yalnızca train kümesinde çalıştı.",
            "- L1 tabanlı SelectFromModel her fold içinde yeniden fit edildi.",
            "- class_weight='balanced' ile azınlık sınıfı dikkate alındı.",
            "- Faz 4'te en iyi model validation verisine göre ayarlanacaktır.",
        ]
    )
    (OUTPUT_DIR / "phase3_summary.txt").write_text(report, encoding="utf-8")

    print("\nÇapraz doğrulama sonuçları:\n")
    print(cv_results.to_string(index=False))
    print("\nValidation sonuçları:\n")
    print(validation_results.to_string(index=False))
    print("\n" + report)


if __name__ == "__main__":
    run_phase3()
