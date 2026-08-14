"""Faz 5 nihai model eğitimi ve test değerlendirmesini çalıştırır.

Amaç:
    Faz 4'te kilitlenen Random Forest pipeline'ını train ve validation
    kümelerinin birleşiminde yeniden eğitmek; daha önce model seçimine
    katılmayan test kümesinde nihai sınıflandırma, sıralama, iş ve
    açıklanabilirlik sonuçlarını üretmek.

Kütüphaneler:
    pathlib, joblib, numpy, pandas, matplotlib, seaborn ve scikit-learn.

Çalıştırma:
    Proje kökünde ``python -m src.phase5_final_evaluation`` komutunu kullanın.
"""

from math import ceil
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
)

from .modeling import (
    classification_metrics,
    positive_class_scores,
    selected_feature_names,
)
from .preprocessing import stratified_train_validation_test_split
from .tuning import SELECTED_RANDOM_FOREST_PARAMS, build_tuned_random_forest_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "bank_marketing.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"
DECISION_THRESHOLD = 0.50


def campaign_ranking_metrics(
    y_true: pd.Series, y_score: np.ndarray, top_fraction: float = 0.10
) -> dict[str, float | int]:
    """En yüksek skorlu müşteri dilimi için precision, recall ve lift hesapla."""
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction 0 ile 1 arasında olmalıdır.")

    top_count = ceil(len(y_true) * top_fraction)
    sorted_positions = np.argsort(y_score)[::-1][:top_count]
    y_array = np.asarray(y_true)
    selected_positives = int(y_array[sorted_positions].sum())
    positive_count = int(y_array.sum())
    prevalence = float(y_array.mean())
    precision_at_top = selected_positives / top_count
    recall_at_top = selected_positives / positive_count
    lift_at_top = precision_at_top / prevalence
    return {
        "top_fraction": top_fraction,
        "contacted_customer_count": top_count,
        "captured_positive_count": selected_positives,
        "precision_at_top": precision_at_top,
        "recall_at_top": recall_at_top,
        "lift_at_top": lift_at_top,
    }


def create_confusion_matrix_plot(y_true: pd.Series, y_pred: np.ndarray) -> None:
    """Nihai confusion matrix grafiğini kaydet."""
    matrix = confusion_matrix(y_true, y_pred)
    figure, axis = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Abone değil", "Abone"],
        yticklabels=["Abone değil", "Abone"],
        ax=axis,
    )
    axis.set(
        title="Nihai Model — Test Confusion Matrix",
        xlabel="Tahmin",
        ylabel="Gerçek",
    )
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "phase5_confusion_matrix.png", dpi=150)
    plt.close(figure)


def create_curve_plot(
    y_true: pd.Series, y_score: np.ndarray, test_prevalence: float
) -> None:
    """ROC ve Precision–Recall eğrilerini tek görselde kaydet."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    RocCurveDisplay.from_predictions(y_true, y_score, ax=axes[0], name="Nihai model")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Rastgele")
    axes[0].set_title("Test ROC Eğrisi")
    axes[0].legend()

    PrecisionRecallDisplay.from_predictions(
        y_true, y_score, ax=axes[1], name="Nihai model"
    )
    axes[1].axhline(
        test_prevalence,
        linestyle="--",
        color="gray",
        label=f"Temel oran ({test_prevalence:.3f})",
    )
    axes[1].set_title("Test Precision–Recall Eğrisi")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "phase5_roc_pr_curves.png", dpi=150)
    plt.close(figure)


def create_feature_importance_plot(feature_importance: pd.DataFrame) -> None:
    """En önemli 20 seçilmiş özniteliği görselleştir."""
    top_features = feature_importance.head(20).sort_values("importance")
    figure, axis = plt.subplots(figsize=(10, 8))
    sns.barplot(data=top_features, x="importance", y="feature", ax=axis)
    axis.set(
        title="Nihai Random Forest — En Önemli 20 Öznitelik",
        xlabel="Impurity tabanlı önem",
        ylabel="Öznitelik",
    )
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "phase5_feature_importance.png", dpi=150)
    plt.close(figure)


def run_phase5() -> None:
    """Kilitli modeli train+validation'da fit et ve testte değerlendir."""
    dataframe = pd.read_csv(DATA_PATH)
    splits = stratified_train_validation_test_split(dataframe)
    X_development = pd.concat([splits.X_train, splits.X_validation])
    y_development = pd.concat([splits.y_train, splits.y_validation])

    final_model = build_tuned_random_forest_pipeline()
    final_model.fit(X_development, y_development)

    test_scores = positive_class_scores(final_model, splits.X_test)
    test_predictions = (test_scores >= DECISION_THRESHOLD).astype("int8")
    test_metrics = classification_metrics(
        splits.y_test, test_predictions, test_scores
    )
    business_metrics = campaign_ranking_metrics(splits.y_test, test_scores)

    matrix = confusion_matrix(splits.y_test, test_predictions)
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    test_metrics.update(
        {
            "decision_threshold": DECISION_THRESHOLD,
            "true_negative": int(true_negative),
            "false_positive": int(false_positive),
            "false_negative": int(false_negative),
            "true_positive": int(true_positive),
        }
    )

    feature_names = selected_feature_names(final_model)
    classifier = final_model.named_steps["classifier"]
    feature_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": classifier.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([test_metrics]).to_csv(
        OUTPUT_DIR / "phase5_test_metrics.csv", index=False
    )
    pd.DataFrame([business_metrics]).to_csv(
        OUTPUT_DIR / "phase5_business_metrics.csv", index=False
    )
    pd.DataFrame(
        classification_report(
            splits.y_test,
            test_predictions,
            target_names=["abone_degil", "abone"],
            output_dict=True,
            zero_division=0,
        )
    ).transpose().to_csv(OUTPUT_DIR / "phase5_classification_report.csv")
    feature_importance.to_csv(
        OUTPUT_DIR / "phase5_feature_importance.csv", index=False
    )
    joblib.dump(final_model, MODEL_DIR / "final_random_forest_pipeline.joblib")

    sns.set_theme(style="whitegrid")
    create_confusion_matrix_plot(splits.y_test, test_predictions)
    create_curve_plot(splits.y_test, test_scores, float(splits.y_test.mean()))
    create_feature_importance_plot(feature_importance)

    report = "\n".join(
        [
            "BANK MARKETING — FAZ 5 NİHAİ TEST RAPORU",
            "=" * 45,
            f"Development boyutu (train+validation): {len(X_development)}",
            f"Test boyutu: {len(splits.X_test)}",
            f"Karar eşiği: {DECISION_THRESHOLD:.2f}",
            f"Test accuracy: {test_metrics['accuracy']:.4f}",
            f"Test precision: {test_metrics['precision']:.4f}",
            f"Test recall: {test_metrics['recall']:.4f}",
            f"Test F1: {test_metrics['f1']:.4f}",
            f"Test ROC-AUC: {test_metrics['roc_auc']:.4f}",
            f"Test PR-AUC: {test_metrics['pr_auc']:.4f}",
            f"Confusion matrix — TN={true_negative}, FP={false_positive}, "
            f"FN={false_negative}, TP={true_positive}",
            "",
            "Kampanya top-%10 sonucu:",
            f"- Önceliklendirilen müşteri: {business_metrics['contacted_customer_count']}",
            f"- Yakalanan gerçek abone: {business_metrics['captured_positive_count']}",
            f"- Precision@10%: {business_metrics['precision_at_top']:.4f}",
            f"- Recall@10%: {business_metrics['recall_at_top']:.4f}",
            f"- Lift@10%: {business_metrics['lift_at_top']:.2f}x",
            "",
            "Kilitli hiperparametreler:",
            *[f"- {name}: {value}" for name, value in SELECTED_RANDOM_FOREST_PARAMS.items()],
            "",
            "Yorumlama notları:",
            "- Feature importance ilişki gösterir; nedensellik göstermez.",
            "- Impurity tabanlı önem çok kategorili/sürekli alanları kayırabilir.",
            "- Eşik değiştirilirse precision–recall dengesi yeniden değerlendirilmelidir.",
            "- Veri eski ve tek bir ülke/banka kampanyasına aittir.",
            "- Gerçek kullanım öncesinde güncel veri, kalibrasyon ve adillik kontrolü gerekir.",
        ]
    )
    (OUTPUT_DIR / "phase5_summary.txt").write_text(report, encoding="utf-8")

    print(report)
    print("\nEn önemli 15 öznitelik:\n")
    print(feature_importance.head(15).to_string(index=False))


if __name__ == "__main__":
    run_phase5()
