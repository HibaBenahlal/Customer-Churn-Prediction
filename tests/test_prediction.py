import unittest

import joblib
import numpy as np
import pandas as pd

from src.predict import predict
from src.preprocessing import MODEL, clean_features, split_data


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = joblib.load(MODEL)
        _, cls.test_features, _, _ = split_data()

    def test_roundtrip_predictions(self):
        frame = self.test_features.head(12)
        pd.testing.assert_frame_equal(
            predict(frame, self.artifact), predict(frame, joblib.load(MODEL))
        )

    def test_unseen_category_and_missing_charge(self):
        frame = self.test_features.head(1).copy()
        frame["PaymentMethod"] = "Unseen method"
        frame["tenure"] = 0
        frame["TotalCharges"] = " "
        self.assertEqual(clean_features(frame)["TotalCharges"].iloc[0], 0)
        result = predict(frame, self.artifact).iloc[0]
        self.assertTrue(np.isfinite(result["churn_probability"]))
        self.assertIn(result["prediction"], ["Churn", "No Churn"])


if __name__ == "__main__":
    unittest.main()

