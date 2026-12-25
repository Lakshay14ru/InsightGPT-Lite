import unittest

from utils.question_classifier import classify_question


class TestQuestionClassifier(unittest.TestCase):
    def test_statistical_question(self):
        self.assertEqual(classify_question("What is the average age?"), "statistical")

    def test_rag_question(self):
        self.assertEqual(classify_question("Describe the dataset"), "rag")

    def test_combined_question(self):
        self.assertEqual(classify_question("Tell me about the average age"), "both")

    def test_unknown_question(self):
        self.assertEqual(classify_question("Hello, how are you?"), "both")

    def test_empty_question(self):
        self.assertEqual(classify_question(""), "both")

    def test_none_question(self):
        self.assertEqual(classify_question(None), "both")

    def test_keyword_boundary(self):
        self.assertEqual(classify_question("Tell me about the passengers"), "rag")

    def test_case_insensitivity(self):
        self.assertEqual(classify_question("WHAT IS THE AVERAGE AGE?"), "statistical")

    def test_punctuation_normalization(self):
        self.assertEqual(classify_question("Describe!!! the dataset..."), "rag")

    def test_overall_survival_rate_question(self):
        self.assertEqual(classify_question("What is the survival rate?"), "statistical")

    def test_survival_rate_by_gender_question(self):
        self.assertEqual(
            classify_question("What was the survival rate by gender?"), "statistical"
        )

    def test_who_survived_question(self):
        self.assertEqual(classify_question("Who survived?"), "rag")

    def test_show_passengers_who_survived_question(self):
        self.assertEqual(classify_question("Show me passengers who survived"), "rag")


if __name__ == "__main__":
    unittest.main()
