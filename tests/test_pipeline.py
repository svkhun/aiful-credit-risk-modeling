"""Regression tests use generated data only."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.data.make_dummy_data import generate_mock_credit_data, generate_mock_datasets
from src.features.engineering import CreditFeatureEngineer, clean_columns
from src.models.train_pipeline import (
    Blend, TARGET, load_data, rank01, select_blend, train_and_evaluate, validate_data,
)


class SyntheticDataTests(unittest.TestCase):
    def test_reproducible_distinct_streams(self):
        train, test = generate_mock_datasets()
        self.assertEqual((len(train), len(test)), (1500, 500))
        self.assertFalse(set(train.ID) & set(test.ID))
        self.assertFalse(train.date_of_birth.iloc[:len(test)].equals(test.date_of_birth))
        self.assertNotIn(TARGET, test)
        self.assertTrue(train.r_additional_income.isna().any())
        self.assertTrue(train.r_additional_income.eq(0).any())
        pd.testing.assert_frame_equal(train, generate_mock_credit_data(1500))


class FeatureTests(unittest.TestCase):
    def test_numeric_strings_missingness_age_and_ratios(self):
        raw = pd.DataFrame({
            "ID": ["A", "B", "C"],
            TARGET: [1, 0, 0],
            "c_monthly_salary": pd.Series(["35,000", "0", "bad"], dtype="string"),
            "Credit Card balance": [100, 20, None],
            "Credit Card count": [2, 1, 0],
            "pms_i_ymd": ["2024-04-03", "2024-04-04", "2024-04-05"],
            "date_of_birth": ["2000-04-04", "2000-04-04", None],
        })
        frame, _ = CreditFeatureEngineer().fit_transform(raw)
        self.assertEqual(frame.c_monthly_salary.tolist(), [35000, 0, 0])
        self.assertEqual(frame.MISS__c_monthly_salary.tolist(), [0, 0, 1])
        self.assertEqual(frame.MISS__date_of_birth.tolist(), [0, 0, 1])
        self.assertEqual(frame.Age.tolist(), [23, 24, 0])
        self.assertAlmostEqual(frame.DTI.iloc[0], 100 / 35001)
        self.assertEqual(frame.Avg_Credit_Card_Bal.tolist(), [50, 20, 0])
        self.assertTrue(np.isfinite(frame.to_numpy()).all())
        for col in ("ID", TARGET, "MISS__ID", f"MISS__{TARGET}"):
            self.assertNotIn(col, frame)

    def test_category_vocabulary_is_local_to_training_fold(self):
        train = pd.DataFrame({"c_occupation": pd.Series(["A", "B", None], dtype="string"),
                              "Province": ["X", "Y", "X"]})
        valid = pd.DataFrame({"Province": ["Z", "Y"], "c_occupation": ["C", "B"]})
        fe = CreditFeatureEngineer()
        fit, held = fe.fit_transform(train, valid)
        self.assertNotIn("C", fit.c_occupation.cat.categories)
        self.assertEqual(fit.c_occupation.tolist(), ["A", "B", "UNK"])
        self.assertEqual(held.c_occupation.tolist(), ["UNK", "B"])
        self.assertEqual(held.Occu_Province.tolist(), ["UNK", "B_Y"])
        self.assertEqual(fit.columns.tolist(), held.columns.tolist())
        self.assertEqual(fit.c_occupation.dtype, held.c_occupation.dtype)
        pd.testing.assert_frame_equal(held, fe.transform(valid))

    def test_colliding_column_names(self):
        with self.assertRaises(ValueError):
            clean_columns(pd.DataFrame(columns=["A B", "A_B"]))


class BlendTests(unittest.TestCase):
    def test_rank_ties_and_constant_scores(self):
        np.testing.assert_allclose(rank01([3, 2, 2, 1]), [1, .5, .5, 0])
        np.testing.assert_array_equal(rank01([2, 2, 2]), [0, 0, 0])

    def test_score_and_rank_blends(self):
        scores = np.array([[.9, .4], [.5, .3], [.2, .6]])
        np.testing.assert_allclose(Blend(.5, False).predict(scores), [.65, .4, .4])
        np.testing.assert_allclose(Blend(.5, True).predict(scores), [.75, .25, .5])
        auc, choice = select_blend([1, 0, 1], scores)
        self.assertEqual(auc, 1.0)
        self.assertGreater(choice.predict(scores)[2], choice.predict(scores)[1])


class PipelineTests(unittest.TestCase):
    def test_explicit_paths_never_fall_back_to_mock_data(self):
        with self.assertRaises(ValueError):
            load_data("train.csv", None)
        with TemporaryDirectory() as directory, self.assertRaises(FileNotFoundError):
            load_data(Path(directory) / "missing.csv", "test.csv")

    def test_invalid_inputs_fail_before_fitting(self):
        train, test = generate_mock_datasets()
        for bad_train, bad_test, folds in (
            (train, test.drop(columns="Province"), 5),
            (train, test.assign(default_12month=0), 5),
            (train.assign(default_12month=0), test, 5),
            (train.assign(ID="duplicate"), test, 5),
            (train, test, 1),
            (train, test, int(train[TARGET].sum()) + 1),
        ):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                validate_data(bad_train, bad_test, folds)

    def test_csv_training_preserves_ids_and_protects_existing_files(self):
        train = generate_mock_credit_data(400)
        test = generate_mock_credit_data(12, is_train=False)
        test["ID"] = [f"{i:05d}" for i in range(len(test))]
        test["Province"] = "New location"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            a, b, output = root / "train.csv", root / "test.csv", root / "scores.csv"
            train.to_csv(a, index=False)
            test[test.columns[::-1]].to_csv(b, index=False)
            auc = train_and_evaluate(a, b, n_splits=2, output_csv=output, iterations=5)
            self.assertTrue(0 <= auc <= 1)
            result = pd.read_csv(output, dtype={"ID": "string"})
            self.assertEqual(result.columns.tolist(), ["ID", TARGET])
            self.assertEqual(result.ID.tolist(), test.ID.tolist())
            self.assertTrue(result[TARGET].between(0, 1).all())
            with self.assertRaises(FileExistsError):
                train_and_evaluate(a, b, n_splits=2, output_csv=a)


if __name__ == "__main__":
    unittest.main()
