import unittest

import pandas as pd

from utils.advanced_analytics import (
    get_statistical_summary,
    get_correlation_matrix,
    get_strong_correlations,
    get_column_insights,
    generate_analytical_insights,
    get_outlier_analysis,
)

class TestAdvancedAnalytics(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame(
            {
                "Age": [20, 25, 30, 35, 40],
                "Salary": [20000, 25000, 30000, 35000, 40000],
                "Score": [50, 60, 70, 80, 90],
                "Category": ["A", "B", "A", "B", "A"],
            }
        )

    def test_statistical_summary(self):
        result = get_statistical_summary(self.df)

        self.assertIsNotNone(result)
        self.assertIn("Age", result.index)
        self.assertIn("Missing", result.columns)
        self.assertEqual(result.loc["Age", "count"], 5)

    def test_statistical_summary_missing_values(self):
        df = pd.DataFrame({"Age": [20, None, 30]})

        result = get_statistical_summary(df)

        self.assertEqual(result.loc["Age", "Missing"], 1)
        self.assertAlmostEqual(result.loc["Age", "Missing %"], 33.33, places=2)

    def test_statistical_summary_without_numeric_columns(self):
        df = pd.DataFrame({"Name": ["A", "B", "C"]})

        self.assertIsNone(get_statistical_summary(df))

    def test_correlation_matrix(self):
        result = get_correlation_matrix(self.df)

        self.assertIsNotNone(result)
        self.assertAlmostEqual(result.loc["Age", "Salary"], 1.0)

    def test_correlation_with_insufficient_columns(self):
        df = pd.DataFrame({"Age": [20, 25, 30]})

        self.assertIsNone(get_correlation_matrix(df))

    def test_strong_correlations(self):
        result = get_strong_correlations(self.df)

        self.assertTrue(len(result) > 0)
        self.assertEqual(result[0]["Correlation"], 1.0)

    def test_constant_column_correlation(self):
        df = pd.DataFrame(
            {
                "Age": [20, 25, 30, 35],
                "Constant": [10, 10, 10, 10],
            }
        )

        result = get_strong_correlations(df)

        self.assertEqual(result, [])

    def test_column_insights(self):
        result = get_column_insights(self.df)

        self.assertEqual(len(result), 3)
        self.assertIn("Age", [item["Column"] for item in result])

    def test_column_insights_with_missing_values(self):
        df = pd.DataFrame({"Age": [20, None, 30]})

        result = get_column_insights(df)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["Mean"], 25.0)

    def test_analytical_insights(self):
        result = generate_analytical_insights(self.df)

        self.assertIsInstance(result, list)
        self.assertTrue(len(result) > 0)
        self.assertTrue(any("records" in item for item in result))

    def test_analytical_insights_with_missing_values(self):
        df = pd.DataFrame({"Age": [20, None, 30]})

        result = generate_analytical_insights(df)

        self.assertTrue(any("missing values" in item for item in result))

    def test_analytical_insights_empty_dataframe(self):
        df = pd.DataFrame()

        result = generate_analytical_insights(df)

        self.assertIsInstance(result, list)
    def test_statistical_summary_distribution_metrics(self):
        result = get_statistical_summary(self.df)

        self.assertIn("skew", result.columns)
        self.assertIn("kurtosis", result.columns)

    def test_single_observation_column(self):
        df = pd.DataFrame({"Age": [25]})

        result = get_column_insights(df)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["Mean"], 25.0)
        self.assertEqual(result[0]["Standard Deviation"], 0.0)

    def test_all_missing_numeric_column(self):
        df = pd.DataFrame({"Age": pd.Series([None, None], dtype="float64")})

        summary = get_statistical_summary(df)
        insights = get_column_insights(df)

        self.assertEqual(summary.loc["Age", "Missing"], 2)
        self.assertEqual(insights, [])

    def test_empty_dataset_with_columns(self):
        df = pd.DataFrame(columns=["Age", "Salary"])

        result = generate_analytical_insights(df)

        self.assertIsInstance(result, list)

    def test_invalid_correlation_threshold(self):
        with self.assertRaises(ValueError):
            get_strong_correlations(self.df, threshold=1.5)

        with self.assertRaises(ValueError):
            get_strong_correlations(self.df, threshold=-0.1)

    def test_right_skewed_distribution(self):
        df = pd.DataFrame({"Income": [1, 2, 3, 4, 100]})

        result = generate_analytical_insights(df)

        self.assertTrue(any("right-skewed" in item for item in result))

    def test_left_skewed_distribution(self):
        df = pd.DataFrame({"Score": [-100, 1, 2, 3, 4]})

        result = generate_analytical_insights(df)

        self.assertTrue(any("left-skewed" in item for item in result))

    def test_outlier_detection(self):
        df = pd.DataFrame({
            "Age": [20, 21, 22, 23, 24, 100]
        })

        result = get_outlier_analysis(df)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["Column"], "Age")
        self.assertEqual(result[0]["Outlier Count"], 1)

    def test_outlier_detection_without_outliers(self):
        df = pd.DataFrame({
            "Score": [10, 11, 12, 13, 14, 15]
        })

        result = get_outlier_analysis(df)

        self.assertEqual(result, [])

    def test_outlier_detection_when_iqr_is_zero(self):
        df = pd.DataFrame({
            "Score": [10, 10, 10, 10, 10, 100]
        })

        result = get_outlier_analysis(df)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["Column"], "Score")
        self.assertEqual(result[0]["Outlier Count"], 1)

    def test_outlier_detection_with_missing_values(self):
        df = pd.DataFrame({
            "Marks": [10, 11, 12, 13, 14, 100, None]
        })

        result = get_outlier_analysis(df)

        self.assertEqual(result[0]["Outlier Count"], 1)

    def test_outlier_detection_without_numeric_columns(self):
        df = pd.DataFrame({
            "Name": ["A", "B", "C"]
        })

        result = get_outlier_analysis(df)

        self.assertEqual(result, [])

    def test_outlier_detection_multiple_columns(self):
        df = pd.DataFrame({
            "Age": [20, 21, 22, 23, 24, 100],
            "Salary": [20000, 21000, 22000, 23000, 24000, 100000]
        })

        result = get_outlier_analysis(df)

        self.assertEqual(len(result), 2)

        columns = [item["Column"] for item in result]

        self.assertIn("Age", columns)
        self.assertIn("Salary", columns)


if __name__ == "__main__":
    unittest.main()