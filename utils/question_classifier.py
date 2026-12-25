import re


def classify_question(question):
    """
    Classify a user question into:
    - statistical
    - rag
    - both

    Uses normalized phrase matching to reduce
    accidental keyword matches.
    """

    if question is None:
        return "both"

    question = str(question).lower().strip()

    if not question:
        return "both"

    # Normalize punctuation and repeated whitespace.
    question = re.sub(r"[^a-z0-9]+", " ", question)
    question = re.sub(r"\s+", " ", question).strip()

    statistical_keywords = [
        # General statistics
        "average",
        "mean",
        "median",
        "mode",
        "minimum",
        "maximum",
        "min",
        "max",
        "sum",
        "total",
        "count",
        "percentage",
        "percent",
        "distribution",
        "standard deviation",
        "variance",
        # Survival statistics
        "survival rate",
        "survival rates",
        "survival percentage",
        "survival percentages",
        # Missing values
        "missing",
        "null",
        "empty",
        # Duplicates
        "duplicate",
        "duplicates",
        "repeated records",
        "repeated rows",
        # Outliers
        "outlier",
        "outliers",
        "unusual values",
        "abnormal values",
        "extreme values",
        # Correlation
        "correlation",
        "correlated",
        "relationship between",
        "strongest relationship",
        "highest correlation",
        # Dataset structure
        "how many rows",
        "how many columns",
        "number of rows",
        "number of columns",
        "data types",
        "numerical columns",
        "categorical columns",
    ]

    rag_keywords = [
        "tell me about",
        "describe",
        "explain the dataset",
        "what is this dataset",
        "what does this dataset",
        "information about",
        "details about",
        "dataset contains",
        "what kind of data",
        "passengers",
        "records",
        "entries",
        "examples",
        "show me",
        "which passengers",
        "who",
    ]

    def contains_keyword(keywords):
        return any(
            re.search(r"\b" + re.escape(keyword) + r"\b", question)
            for keyword in keywords
        )

    statistical_match = contains_keyword(statistical_keywords)
    rag_match = contains_keyword(rag_keywords)

    if statistical_match and rag_match:
        return "both"

    if statistical_match:
        return "statistical"

    if rag_match:
        return "rag"

    # Preserve the existing fallback behaviour.
    return "both"
