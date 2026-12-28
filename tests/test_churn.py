import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predict import explain_customer, risk_level
from src.preprocess import FEATURES, load_data, split_features_target
from src.segments import EXAMPLE_CUSTOMERS, tenure_band


class ChurnTests(unittest.TestCase):
    def test_dataset_loads_and_cleans(self):
        df = load_data()
        self.assertGreater(len(df), 7000)
        self.assertFalse(df["TotalCharges"].isna().any())
        X, y = split_features_target(df)
        self.assertEqual(len(X), len(y))
        self.assertEqual(set(y.unique()), {0, 1})

    def test_risk_levels(self):
        self.assertEqual(risk_level(0.8), "HIGH")
        self.assertEqual(risk_level(0.5), "MEDIUM")
        self.assertEqual(risk_level(0.1), "LOW")

    def test_explanation_flags_month_to_month(self):
        customer = {
            "Contract": "Month-to-month",
            "tenure": 2,
            "MonthlyCharges": 90,
            "InternetService": "Fiber optic",
            "TechSupport": "No",
            "OnlineSecurity": "No",
            "PaymentMethod": "Electronic check",
        }
        reasons = explain_customer(customer)
        self.assertTrue(any("Month-to-month" in reason for reason in reasons))

    def test_example_customers_cover_all_features(self):
        self.assertEqual(len(EXAMPLE_CUSTOMERS), 4)
        for customer in EXAMPLE_CUSTOMERS.values():
            self.assertEqual(set(customer), set(FEATURES))

    def test_tenure_bands(self):
        self.assertEqual(tenure_band(2), "0-12 months")
        self.assertEqual(tenure_band(60), "49+ months")


if __name__ == "__main__":
    unittest.main()
