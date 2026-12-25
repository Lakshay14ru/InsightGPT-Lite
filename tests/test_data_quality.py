import unittest

import pandas as pd

from utils.data_quality import calculate_data_quality


class TestDataQuality(unittest.TestCase):

    def test_clean_dataset(self):
        df = pd.DataFrame({
            "Age": [20, 25, 30, 35],
            "City": ["A", "B", "C", "D"],
        })

        result = calculate_data_quality(df)

        self.assertEqual(result["quality_score"], 100)
        self.assertEqual(result["missing_values"], 0)
        self.assertEqual(result["duplicate_records"], 0)

    def test_missing_values(self):
        df = pd.DataFrame({
            "Age": [20, None, 30, 40],
            "Score": [50, 60, 70, 80],
        })

        result = calculate_data_quality(df)

        self.assertEqual(result["missing_values"], 1)
        self.assertEqual(result["missing_percentage"], 12.5)
        self.assertEqual(result["missing_status"], "Moderate Missing Data")

    def test_duplicate_records(self):
        df = pd.DataFrame({
            "Age": [20, 25, 25],
            "City": ["A", "B", "B"],
        })

        result = calculate_data_quality(df)

        self.assertEqual(result["duplicate_records"], 1)
        self.assertAlmostEqual(result["duplicate_percentage"], 33.33, places=2)
        self.assertEqual(result["duplicate_status"], "High Duplicates")

    def test_outlier_results(self):
        df = pd.DataFrame({"Age": range(10)})

        outliers = {
            "Age": {"Outliers": 2}
        }

        result = calculate_data_quality(df, outliers)

        self.assertEqual(result["total_outliers"], 2)
        self.assertEqual(result["outlier_percentage"], 20.0)
        self.assertEqual(result["outlier_status"], "High Potential Outliers")

    def test_column_type_counts(self):
        df = pd.DataFrame({
            "Age": [20, 25, 30],
            "Score": [50, 60, 70],
            "City": ["A", "B", "C"],
        })

        result = calculate_data_quality(df)

        self.assertEqual(result["numerical_columns"], 2)
        self.assertEqual(result["categorical_columns"], 1)

    def test_empty_dataset(self):
        df = pd.DataFrame(columns=["Age", "City"])

        result = calculate_data_quality(df)

        self.assertEqual(result["quality_score"], 100)
        self.assertEqual(result["missing_values"], 0)
        self.assertEqual(result["duplicate_records"], 0)

    def test_quality_score_with_missing_values(self):
        df = pd.DataFrame({
            "Age": [None, None, None, None],
            "Score": [50, 60, 70, 80],
        })

        result = calculate_data_quality(df)

        self.assertEqual(result["quality_score"], 60)
        self.assertEqual(result["missing_percentage"], 50.0)


if __name__ == "__main__":
    unittest.main()
