import re


def detect_groupwise_question(question, df):
    """Detect group-wise questions using the uploaded dataset's columns."""

    result = {
        "is_groupwise": False,
        "group_column": None,
        "value_column": None,
    }

    if df is None or df.empty or not isinstance(question, str):
        return result

    def normalize(value):
        return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()

    q = normalize(question)

    categorical_columns = df.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()

    numerical_columns = df.select_dtypes(include="number").columns.tolist()

    group_candidates = []

    for column in categorical_columns:
        name = normalize(column)

        if name and re.search(r"\b" + re.escape(name) + r"\b", q):
            group_candidates.append(column)

    aliases = {
        "gender": ["sex", "gender"],
        "sex": ["sex", "gender"],
        "female": ["sex", "gender"],
        "females": ["sex", "gender"],
        "male": ["sex", "gender"],
        "males": ["sex", "gender"],
        "women": ["sex", "gender"],
        "men": ["sex", "gender"],
        "school": ["school"],
        "class": ["class", "pclass"],
        "department": ["department", "dept"],
    }

    for keyword, possible_names in aliases.items():
        if re.search(r"\b" + re.escape(keyword) + r"\b", q):
            for column in categorical_columns:
                if normalize(column) in possible_names:
                    group_candidates.append(column)

    group_candidates = list(dict.fromkeys(group_candidates))

    group_column = group_candidates[0] if len(group_candidates) == 1 else None

    value_candidates = []

    for column in numerical_columns:
        name = normalize(column)

        if name and re.search(r"\b" + re.escape(name) + r"\b", q):
            value_candidates.append(column)

    if not value_candidates and any(
        term in q.split() for term in ["grade", "grades", "score", "scores", "marks"]
    ):
        for column in numerical_columns:
            if normalize(column) == "g3":
                value_candidates.append(column)
                break

    if not value_candidates:
        value_aliases = {
            "age": ["age"],
            "salary": ["salary", "income", "wage"],
            "fare": ["fare", "price"],
        }

        for keyword, possible_names in value_aliases.items():
            if re.search(r"\b" + re.escape(keyword) + r"\b", q):
                for column in numerical_columns:
                    if normalize(column) in possible_names:
                        value_candidates.append(column)

                if value_candidates:
                    break

    value_column = value_candidates[0] if len(value_candidates) == 1 else None

    groupwise_keywords = [
        "by",
        "each",
        "per",
        "among",
        "compare",
        "group",
        "highest",
        "lowest",
        "female",
        "females",
        "male",
        "males",
        "women",
        "men",
    ]

    is_groupwise = (
        group_column is not None
        and value_column is not None
        and any(
            re.search(r"\b" + re.escape(word) + r"\b", q) for word in groupwise_keywords
        )
    )

    return {
        "is_groupwise": is_groupwise,
        "group_column": group_column,
        "value_column": value_column,
    }


# ============================================
# SURVIVAL QUESTION DETECTION
# ============================================


def detect_survival_question(question, df):
    """Detect overall, groupwise and passenger-record survival questions."""

    result = {
        "is_survival": False,
        "mode": "none",
        "group_column": None,
        "survival_column": None,
    }

    if question is None or not isinstance(question, str) or df is None or df.empty:
        return result

    q = re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()

    if not q:
        return result

    survival_column = next(
        (column for column in df.columns if str(column).strip().lower() == "survived"),
        None,
    )

    if survival_column is None:
        return result

    survival_terms = [
        "survival",
        "survive",
        "survived",
        "survivor",
        "survivors",
    ]

    if not any(
        re.search(r"\b" + re.escape(term) + r"\b", q) for term in survival_terms
    ):
        return result

    result["survival_column"] = survival_column

    passenger_record_phrases = [
        "who survived",
        "who did not survive",
        "who didnt survive",
        "who didn t survive",
        "passengers who survived",
        "passengers who did not survive",
        "passengers who didnt survive",
        "passengers who didn t survive",
        "which passengers survived",
        "which passengers did not survive",
        "show passengers",
        "list passengers",
        "display passengers",
        "find passengers",
        "passenger names",
        "names of survivors",
        "names of passengers",
        "show me survivors",
        "list survivors",
        "display survivors",
    ]

    if any(phrase in q for phrase in passenger_record_phrases):
        result["mode"] = "passenger_records"
        return result

    normalized_columns = {
        re.sub(r"[^a-z0-9]+", " ", str(column).lower()).strip(): column
        for column in df.columns
    }

    group_aliases = {
        "gender": ["sex", "gender"],
        "female": ["sex", "gender"],
        "male": ["sex", "gender"],
        "women": ["sex", "gender"],
        "men": ["sex", "gender"],
        "class": ["pclass", "class"],
        "passenger class": ["pclass", "class"],
        "embarked": ["embarked"],
        "port": ["embarked"],
    }

    group_column = None

    for normalized_name, original_column in normalized_columns.items():
        if (
            normalized_name
            and re.search(
                r"\b" + re.escape(normalized_name) + r"\b",
                q,
            )
            and original_column != survival_column
        ):
            group_column = original_column
            break

    if group_column is None:
        for keyword, possible_columns in group_aliases.items():
            if re.search(r"\b" + re.escape(keyword) + r"\b", q):
                for possible_name in possible_columns:
                    if possible_name in normalized_columns:
                        group_column = normalized_columns[possible_name]
                        break

            if group_column is not None:
                break

    result["is_survival"] = True

    if group_column is not None:
        result["mode"] = "groupwise"
        result["group_column"] = group_column
    else:
        result["mode"] = "overall"

    return result
