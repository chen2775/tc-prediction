"""Tests use only example formulas and a stub. No fitting, model files or data."""
import unittest
from unittest.mock import Mock

import numpy as np

import tc_v1_train_predict_all_in_one as train
from predict import features, predict


class V1Test(unittest.TestCase):
    def test_training_and_inference_agree(self):
        examples = ["La5Ni4O13", "La2.1Sm2.9Ni4O13", "MgB2", "Ca(OH)2"]
        columns, x = features(examples)
        self.assertEqual(x.shape, (len(examples), 135))
        self.assertEqual(sum(c.startswith("frac_") for c in columns), 118)
        np.testing.assert_allclose(x[:, :118].sum(axis=1), 1)
        for formula, row in zip(examples, x, strict=True):
            train_row = train.featurize_formula(formula)
            self.assertEqual(columns, list(train_row))
            np.testing.assert_allclose(row, list(train_row.values()), rtol=0, atol=1e-12)

    def test_formula_scale(self):
        cols, x = features(["La5Ni4O13", "La10Ni8O26"])
        np.testing.assert_allclose(x[0, :118], x[1, :118])
        np.testing.assert_allclose(x[:, cols.index("total_atoms")], [22, 44])

    def test_invalid_input(self):
        for value in ["La5-xSmxNi4O13", "La3Ni2O7-δ", "Xx2", "Ca(OH", "Ni0O"]:
            with self.subTest(formula=value), self.assertRaises(ValueError):
                features([value])

    def test_protocol(self):
        self.assertEqual((train.RANDOM_STATE, train.TEST_SIZE, train.VALID_SIZE),
                         (2023, 0.1, 0.1))
        self.assertEqual(set(train.build_candidate_models()),
                         {"extra_trees", "random_forest", "hist_gbrt"})

    def test_bundle_checks(self):
        cols, x = features(["MgB2"])
        stub = Mock(n_features_in_=135)
        stub.predict.return_value = np.array([1.0])
        bundle = dict(model=stub, feature_columns=cols, X_test=x, y_pred_test=[1.0])
        np.testing.assert_equal(predict(bundle, cols, x), [1.0])
        with self.assertRaises(ValueError):
            predict(bundle, cols[::-1], x)
        with self.assertRaises(ValueError):
            predict(dict(bundle, y_pred_test=[2.0]), cols, x)


if __name__ == "__main__":
    unittest.main()
