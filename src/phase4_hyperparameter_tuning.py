"""Faz 4 Random Forest hiperparametre ayarlamasını çalıştırır.

Amaç:
    RandomizedSearchCV ile yalnızca train kümesinde Random Forest
    hiperparametrelerini PR-AUC metriğine göre aramak ve bulunan modeli
    baseline Random Forest ile validation kümesinde karşılaştırmak.
    Test kümesi bu fazda kullanılmaz.

Kütüphaneler:
    json, pathlib, pandas, matplotlib, seaborn ve scikit-learn.

Çalıştırma:
    Proje kökünde ``python -m src.phase4_hyperparameter_tuning`` komutunu
    kullanın.
"""

import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .modeling import (
    baseline_models,
    build_model_pipeline,
    classification_metrics,
    positive_class_scores,
)
from .preprocessing import stratified_train_validation_test_split
from .tuning import build_random_forest_search


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "bank_marketing.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def validation_metrics(model, X_validation, y_validation) -> dict[str, float]:
    """Fit edilmiş modelin validation metriklerini hesapla."""
    predictions = model.predict(X_validation)
    scores = positive_class_scores(model, X_validation)
    return classification_metrics(y_validation, predictions, scores)


def create_tuning_plots(
    search_results: pd.DataFrame, validation_results: pd.DataFrame
) -> None:
    """Arama ve validation karşılaştırma grafiklerini kaydet."""
    sns.set_theme(style="whitegrid")

    top_results = search_results.nsmallest(10, "rank_test_score").copy()
    top_results["candidate"] = [f"Aday {index + 1}" for index in range(len(top_results))]
    figure, axis = plt.subplots(figsize=(10, 6))
    sns.barplot(data=top_results, x="mean_test_score", y="candidate", ax=axis)
    minimum_score = top_results["mean_test_score"].min()
    maximum_score = top_results["mean_test_score"].max()
    axis.set(
        title="RandomizedSearchCV — En İyi 10 Aday",
        xlabel="Ortalama CV PR-AUC",
        ylabel="",
        xlim=(max(0, minimum_score - 0.01), maximum_score + 0.005),
    )
    for container in axis.containers:
        axis.bar_label(container, fmt="%.3f", padding=3)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "phase4_search_top_candidates.png", dpi=150)
    plt.close(figure)

    plot_data = validation_results.melt(
        id_vars="model",
        value_vars=["precision", "recall", "f1", "roc_auc", "pr_auc"],
        var_name="metric",
        value_name="score",
    )
    figure, axis = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_data, x="metric", y="score", hue="model", ax=axis)
    axis.set(
        title="Baseline ve Ayarlanmış Random Forest — Validation",
        xlabel="Metrik",
        ylabel="Skor",
        ylim=(0, 1),
    )
    axis.legend(title="Model")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "phase4_validation_comparison.png", dpi=150)
    plt.close(figure)


def run_phase4(n_iter: int = 15, cv_splits: int = 3) -> None:
    """Hiperparametre aramasını ve validation karşılaştırmasını çalıştır."""
    dataframe = pd.read_csv(DATA_PATH)
    splits = stratified_train_validation_test_split(dataframe)

    search = build_random_forest_search(n_iter=n_iter, cv_splits=cv_splits)
    search.fit(splits.X_train, splits.y_train)

    baseline = build_model_pipeline(baseline_models()["random_forest"])
    baseline.fit(splits.X_train, splits.y_train)

    baseline_metrics = validation_metrics(
        baseline, splits.X_validation, splits.y_validation
    )
    tuned_metrics = validation_metrics(
        search.best_estimator_, splits.X_validation, splits.y_validation
    )
    validation_results = pd.DataFrame(
        [
            {"model": "baseline_random_forest", **baseline_metrics},
            {"model": "tuned_random_forest", **tuned_metrics},
        ]
    ).sort_values(["pr_auc", "f1"], ascending=False)

    selected_model = validation_results.iloc[0]["model"]
    search_results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    result_columns = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_train_score",
        "std_train_score",
        "mean_fit_time",
        "params",
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    search_results[result_columns].to_csv(
        OUTPUT_DIR / "phase4_randomized_search_results.csv", index=False
    )
    validation_results.to_csv(
        OUTPUT_DIR / "phase4_validation_results.csv", index=False
    )
    (OUTPUT_DIR / "phase4_best_params.json").write_text(
        json.dumps(search.best_params_, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    create_tuning_plots(search_results, validation_results)

    tuned_row = validation_results.loc[
        validation_results["model"] == "tuned_random_forest"
    ].iloc[0]
    baseline_row = validation_results.loc[
        validation_results["model"] == "baseline_random_forest"
    ].iloc[0]
    report = "\n".join(
        [
            "BANK MARKETING — FAZ 4 HİPERPARAMETRE AYARLAMA RAPORU",
            "=" * 57,
            f"Aranan aday sayısı: {n_iter}",
            f"Çapraz doğrulama katı: {cv_splits}",
            "Optimizasyon metriği: CV PR-AUC",
            f"En iyi CV PR-AUC: {search.best_score_:.4f}",
            f"Baseline validation PR-AUC: {baseline_row['pr_auc']:.4f}",
            f"Tuned validation PR-AUC: {tuned_row['pr_auc']:.4f}",
            f"Tuned validation F1: {tuned_row['f1']:.4f}",
            f"Validation kararına göre seçilen model: {selected_model}",
            "",
            "En iyi hiperparametreler:",
            json.dumps(search.best_params_, indent=2, ensure_ascii=False),
            "",
            "Yöntem notları:",
            "- Arama ve refit yalnızca train kümesinde yapıldı.",
            "- Validation yalnızca aday ile baseline arasında seçim için kullanıldı.",
            "- Test kümesi açılmadı ve nihai performans raporlanmadı.",
            "- Faz 5'te seçilen yapı train+validation üzerinde yeniden eğitilecektir.",
        ]
    )
    (OUTPUT_DIR / "phase4_summary.txt").write_text(report, encoding="utf-8")

    print("\nEn iyi hiperparametreler:\n")
    print(json.dumps(search.best_params_, indent=2, ensure_ascii=False))
    print("\nValidation karşılaştırması:\n")
    print(validation_results.to_string(index=False))
    print("\n" + report)


if __name__ == "__main__":
    run_phase4()
