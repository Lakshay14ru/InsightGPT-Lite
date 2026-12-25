import unittest

import pandas as pd

from utils.question_intent import detect_question_intent as _detect_question_intent
from utils.statistical_question import (
    detect_groupwise_question,
    detect_survival_question,
)


class TestQuestionIntent(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "Age": [20, 25, 30],
                "Sex": ["female", "male", "female"],
                "Survived": [1, 0, 1],
                "Fare": [100, 200, 300],
                "Pclass": [1, 2, 3],
            }
        )

    def test_general_question(self):
        self.assertEqual(_detect_question_intent("Hello", self.df), "general")

    def test_empty_question(self):
        self.assertEqual(_detect_question_intent("", self.df), "general")

    def test_none_question(self):
        self.assertEqual(_detect_question_intent(None, self.df), "general")

    def test_survival_question(self):
        self.assertEqual(
            _detect_question_intent("What is the survival rate?", self.df),
            "survival",
        )

    def test_survival_priority_over_groupwise(self):
        self.assertEqual(
            _detect_question_intent("What is the survival rate by gender?", self.df),
            "survival",
        )

    def test_groupwise_question(self):
        self.assertEqual(
            _detect_question_intent("What is the average by gender?", self.df),
            "groupwise",
        )

    def test_outlier_question(self):
        self.assertEqual(
            _detect_question_intent("Find unusual values", self.df),
            "outlier",
        )

    def test_correlation_question(self):
        self.assertEqual(
            _detect_question_intent("Find correlation between Age and Fare", self.df),
            "correlation",
        )

    def test_missing_values_question(self):
        self.assertEqual(
            _detect_question_intent("How many missing values?", self.df),
            "missing",
        )

    def test_duplicate_question(self):
        self.assertEqual(
            _detect_question_intent("Find duplicate records", self.df),
            "duplicate",
        )

    def test_median_age_question(self):
        self.assertEqual(
            _detect_question_intent("What is the median age?", self.df),
            "median",
        )

    def test_average_age_question(self):
        self.assertEqual(
            _detect_question_intent("What is the average age?", self.df),
            "age",
        )

    def test_count_question(self):
        self.assertEqual(
            _detect_question_intent("How many rows are there?", self.df),
            "count",
        )

    def test_average_question(self):
        self.assertEqual(
            _detect_question_intent("What is the average fare?", self.df),
            "average",
        )

    def test_minimum_question(self):
        self.assertEqual(
            _detect_question_intent("Find the minimum fare", self.df),
            "minimum",
        )

    def test_maximum_question(self):
        self.assertEqual(
            _detect_question_intent("Find the maximum fare", self.df),
            "maximum",
        )

    def test_case_insensitivity(self):
        self.assertEqual(
            _detect_question_intent("WHAT IS THE MEDIAN AGE?", self.df),
            "median",
        )


class TestGroupwiseQuestionDetection(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "Age": [20, 25, 30, 22],
                "Sex": ["female", "male", "female", "male"],
                "School": ["A", "B", "A", "B"],
                "G3": [15, 12, 18, 14],
                "Fare": [100, 200, 300, 150],
            }
        )

    def test_average_age_by_gender(self):
        result = detect_groupwise_question(
            "What is the average age by gender?", self.df
        )

        self.assertTrue(result["is_groupwise"])
        self.assertEqual(result["group_column"], "Sex")
        self.assertEqual(result["value_column"], "Age")

    def test_average_grade_by_school(self):
        result = detect_groupwise_question("Compare grades by school", self.df)

        self.assertTrue(result["is_groupwise"])
        self.assertEqual(result["group_column"], "School")
        self.assertEqual(result["value_column"], "G3")

    def test_average_fare_by_gender(self):
        result = detect_groupwise_question("Compare average fare by gender", self.df)

        self.assertTrue(result["is_groupwise"])
        self.assertEqual(result["group_column"], "Sex")
        self.assertEqual(result["value_column"], "Fare")

    def test_female_wording(self):
        result = detect_groupwise_question(
            "What is the average age among females?", self.df
        )

        self.assertTrue(result["is_groupwise"])
        self.assertEqual(result["group_column"], "Sex")
        self.assertEqual(result["value_column"], "Age")

    def test_multiple_group_columns(self):
        result = detect_groupwise_question(
            "Compare average age by gender and school", self.df
        )

        self.assertFalse(result["is_groupwise"])
        self.assertIsNone(result["group_column"])

    def test_none_question(self):
        result = detect_groupwise_question(None, self.df)

        self.assertFalse(result["is_groupwise"])

    def test_empty_dataframe(self):
        result = detect_groupwise_question(
            "What is the average age by gender?",
            pd.DataFrame(),
        )

        self.assertFalse(result["is_groupwise"])


class TestSurvivalQuestionDetection(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "Age": [20, 25, 30],
                "Sex": ["female", "male", "female"],
                "Survived": [1, 0, 1],
                "Pclass": [1, 2, 3],
            }
        )

    def test_overall_survival_question(self):
        result = detect_survival_question("What is the survival rate?", self.df)

        self.assertTrue(result["is_survival"])
        self.assertEqual(result["mode"], "overall")

    def test_groupwise_survival_by_gender(self):
        result = detect_survival_question(
            "What is the survival rate by gender?", self.df
        )

        self.assertTrue(result["is_survival"])
        self.assertEqual(result["mode"], "groupwise")
        self.assertEqual(result["group_column"], "Sex")

    def test_groupwise_survival_by_class(self):
        result = detect_survival_question(
            "Compare survival by passenger class", self.df
        )

        self.assertTrue(result["is_survival"])
        self.assertEqual(result["mode"], "groupwise")
        self.assertEqual(result["group_column"], "Pclass")

    def test_who_survived_is_passenger_records(self):
        result = detect_survival_question("Who survived?", self.df)

        self.assertFalse(result["is_survival"])
        self.assertEqual(result["mode"], "passenger_records")

    def test_who_did_not_survive_is_passenger_records(self):
        result = detect_survival_question(
            "Show passengers who did not survive", self.df
        )

        self.assertFalse(result["is_survival"])
        self.assertEqual(result["mode"], "passenger_records")

    def test_non_survival_question(self):
        result = detect_survival_question("What is the average age?", self.df)

        self.assertFalse(result["is_survival"])
        self.assertEqual(result["mode"], "none")


if __name__ == "__main__":
    unittest.main()
