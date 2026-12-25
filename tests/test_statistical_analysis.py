import unittest

import pandas as pd

from utils.statistical_analysis import (
    category_counts,
    groupwise_analysis,
    highest_group_average,
    lowest_group_average,
    numerical_summary,
    overall_survival_rate,
    survival_rate_by_group,
)


class TestStatisticalAnalysis(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "school": ["A", "A", "B", "B"],
                "sex": ["F", "M", "F", "M"],
                "G3": [10, 12, 14, 16],
                "absences": [2, 4, 6, 8],
            }
        )

    def test_groupwise_average(self):
        result = groupwise_analysis(self.df, "school", "G3")

        self.assertIsNotNone(result)
        self.assertEqual(len(result), 2)

        school_a = result[result["school"] == "A"]["mean"].iloc[0]

        self.assertEqual(school_a, 11.0)

    def test_highest_group_average(self):
        result = highest_group_average(self.df, "school", "G3")

        self.assertIsNotNone(result)
        self.assertEqual(result["group"], "B")
        self.assertEqual(result["value"], 15.0)

    def test_lowest_group_average(self):
        result = lowest_group_average(self.df, "school", "G3")

        self.assertIsNotNone(result)
        self.assertEqual(result["group"], "A")
        self.assertEqual(result["value"], 11.0)

    def test_invalid_column(self):
        result = groupwise_analysis(self.df, "unknown", "G3")

        self.assertIsNone(result)

    def test_category_counts(self):
        result = category_counts(self.df, "school")

        self.assertIsNotNone(result)
        self.assertEqual(result["Count"].sum(), 4)

    def test_numerical_summary(self):
        result = numerical_summary(self.df)

        self.assertIsNotNone(result)
        self.assertIn("G3", result["Column"].tolist())

    def test_overall_survival_rate(self):
        df = pd.DataFrame({"Survived": [1, 0, 1, 1, 0]})

        result = overall_survival_rate(df)

        self.assertEqual(result["Total"], 5)
        self.assertEqual(result["Survived"], 3)
        self.assertEqual(result["Not_Survived"], 2)
        self.assertEqual(result["Survival_Rate"], 60.0)
        self.assertEqual(result["Excluded_Records"], 0)

    def test_survival_rate_by_group(self):
        df = pd.DataFrame(
            {"Sex": ["female", "female", "male", "male"], "Survived": [1, 1, 1, 0]}
        )

        result = survival_rate_by_group(df, "Sex")

        female_rate = result.loc[result["Sex"] == "female", "Survival_Rate"].iloc[0]

        male_rate = result.loc[result["Sex"] == "male", "Survival_Rate"].iloc[0]

        self.assertEqual(female_rate, 100.0)
        self.assertEqual(male_rate, 50.0)

    def test_survival_missing_and_invalid_values(self):
        df = pd.DataFrame({"Survived": [1, 0, None, 2, "invalid"]})

        result = overall_survival_rate(df)

        self.assertEqual(result["Total"], 2)
        self.assertEqual(result["Survived"], 1)
        self.assertEqual(result["Survival_Rate"], 50.0)
        self.assertEqual(result["Excluded_Records"], 3)

    def test_survival_invalid_dataframe(self):
        self.assertIsNone(overall_survival_rate(None))
        self.assertIsNone(overall_survival_rate(pd.DataFrame()))

    def test_survival_missing_column(self):
        df = pd.DataFrame({"Result": [1, 0, 1]})

        self.assertIsNone(overall_survival_rate(df))
        self.assertIsNone(survival_rate_by_group(df, "Sex"))

    def test_survival_invalid_group_column(self):
        df = pd.DataFrame({"Sex": ["female", "male"], "Survived": [1, 0]})

        self.assertIsNone(survival_rate_by_group(df, "Unknown"))


if __name__ == "__main__":
    unittest.main()
