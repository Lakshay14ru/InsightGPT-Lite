import re


def detect_question_intent(question, dataframe=None):
    """
    Detect the primary statistical intent of a user question.

    Returns a supported intent label used by the
    statistical context builder.
    """

    if question is None:
        return "general"

    q = re.sub(r"[^a-z0-9]+", " ", str(question).lower()).strip()

    if not q:
        return "general"

    def contains(*phrases):
        return any(
            re.search(r"\b" + re.escape(phrase) + r"\b", q) for phrase in phrases
        )

    # Survival questions
    if contains("survival", "survived"):
        return "survival"

    # Group-wise questions
    if contains(
        "which gender",
        "which group",
        "which category",
        "by gender",
        "by group",
        "average by",
        "mean by",
        "highest average",
        "lowest average",
        "highest mean",
        "lowest mean",
    ):
        return "groupwise"

    # Outlier questions
    if contains(
        "outlier",
        "outliers",
        "unusual value",
        "unusual values",
        "extreme value",
        "extreme values",
        "abnormal value",
        "abnormal values",
    ):
        return "outlier"

    # Correlation questions
    if contains(
        "correlation",
        "correlated",
        "relationship between",
        "relationship among",
    ):
        return "correlation"

    # Missing values
    if contains(
        "missing",
        "null",
        "nan",
        "empty value",
        "empty values",
    ):
        return "missing"

    # Duplicate records
    if contains("duplicate", "duplicates"):
        return "duplicate"

    # Median must come before age
    if contains("median"):
        return "median"

    # Age questions
    if contains("age"):
        return "age"

    # Count questions
    if contains("how many", "count", "number of"):
        return "count"

    # Average questions
    if contains("average", "mean"):
        return "average"

    # Minimum questions
    if contains("minimum", "lowest value", "smallest"):
        return "minimum"

    # Maximum questions
    if contains("maximum", "highest value", "largest"):
        return "maximum"

    return "general"
