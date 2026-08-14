"""Faz 2 öznitelik mühendisliği ve ön işleme testleri."""

import unittest

import numpy as np
import pandas as pd

from src.features import BankMarketingFeatureEngineer
from src.phase5_final_evaluation import campaign_ranking_metrics
from src.modeling import baseline_models, build_model_pipeline
from src.preprocessing import (
    build_preprocessing_pipeline,
    stratified_train_validation_test_split,
)
from src.tuning import (
    SELECTED_RANDOM_FOREST_PARAMS,
    build_tuned_random_forest_pipeline,
    build_random_forest_search,
    random_forest_parameter_distributions,
)


class FeatureEngineerTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "age": [30, 45],
                "balance": [100, 250],
                "housing": ["yes", "no"],
                "loan": ["no", "yes"],
                "day_of_week": [5, 18],
                "duration": [120, 300],
                "campaign": [2, 1],
                "pdays": [-1, 30],
                "previous": [0, 2],
            }
        )

    def test_creates_features_without_mutating_input(self):
        original = self.frame.copy(deep=True)
        result = BankMarketingFeatureEngineer().fit_transform(self.frame)

        pd.testing.assert_frame_equal(self.frame, original)
        self.assertNotIn("duration", result.columns)
        self.assertNotIn("day_of_week", result.columns)
        self.assertEqual(result["was_previously_contacted"].tolist(), [0, 1])
        self.assertEqual(result["total_contacts"].tolist(), [2, 3])
        self.assertEqual(result["has_any_loan"].tolist(), [1, 1])


class PreprocessingIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataframe = pd.read_csv("data/bank_marketing.csv")

    def test_stratified_split_sizes_and_disjoint_indices(self):
        splits = stratified_train_validation_test_split(self.dataframe)

        self.assertEqual(
            [len(splits.X_train), len(splits.X_validation), len(splits.X_test)],
            [27126, 9042, 9043],
        )
        train_indices = set(splits.X_train.index)
        validation_indices = set(splits.X_validation.index)
        test_indices = set(splits.X_test.index)
        self.assertTrue(train_indices.isdisjoint(validation_indices))
        self.assertTrue(train_indices.isdisjoint(test_indices))
        self.assertTrue(validation_indices.isdisjoint(test_indices))

    def test_pipeline_removes_missing_values_and_duration(self):
        splits = stratified_train_validation_test_split(self.dataframe)
        pipeline = build_preprocessing_pipeline()
        transformed = pipeline.fit_transform(splits.X_train, splits.y_train)
        feature_names = pipeline.named_steps[
            "column_transformer"
        ].get_feature_names_out()

        self.assertFalse(np.isnan(transformed).any())
        self.assertNotIn("duration", feature_names)
        self.assertIn("total_contacts", feature_names)
        self.assertIn("poutcome_unknown", feature_names)

    def test_all_model_pipelines_include_supervised_feature_selection(self):
        for classifier in baseline_models().values():
            pipeline = build_model_pipeline(classifier)
            self.assertEqual(
                list(pipeline.named_steps),
                ["preprocessing", "feature_selection", "classifier"],
            )

    def test_random_forest_search_targets_pipeline_parameters(self):
        parameter_space = random_forest_parameter_distributions()
        self.assertTrue(parameter_space)
        self.assertTrue(
            all(name.startswith("classifier__") for name in parameter_space)
        )
        search = build_random_forest_search(n_iter=2, cv_splits=2)
        self.assertEqual(search.scoring, "average_precision")
        self.assertEqual(search.n_iter, 2)

    def test_locked_tuned_model_uses_selected_parameters(self):
        pipeline = build_tuned_random_forest_pipeline()
        classifier = pipeline.named_steps["classifier"]
        for name, value in SELECTED_RANDOM_FOREST_PARAMS.items():
            self.assertEqual(classifier.get_params()[name], value)

    def test_campaign_ranking_metrics(self):
        metrics = campaign_ranking_metrics(
            pd.Series([0, 1, 0, 1, 0]),
            np.array([0.1, 0.9, 0.2, 0.8, 0.3]),
            top_fraction=0.40,
        )
        self.assertEqual(metrics["contacted_customer_count"], 2)
        self.assertEqual(metrics["captured_positive_count"], 2)
        self.assertEqual(metrics["precision_at_top"], 1.0)
        self.assertEqual(metrics["recall_at_top"], 1.0)


if __name__ == "__main__":
    unittest.main()
