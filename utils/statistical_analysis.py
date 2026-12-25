import pandas as pd

# ============================================
# GROUP-WISE NUMERICAL ANALYSIS
# ============================================


def groupwise_analysis(df, group_column, value_column):
    """Calculate numerical statistics for each group."""

    if df is None or df.empty:
        return None

    if group_column not in df.columns or value_column not in df.columns:
        return None

    if not pd.api.types.is_numeric_dtype(df[value_column]):
        return None

    result = (
        df.groupby(group_column, dropna=False)[value_column]
        .agg(["count", "mean", "median", "min", "max"])
        .round(3)
        .reset_index()
    )

    return result


# ============================================
# CATEGORY COUNTS
# ============================================


def category_counts(df, column):
    """Calculate the number of records in each category."""

    if df is None or df.empty or column not in df.columns:
        return None

    result = df[column].value_counts(dropna=False).reset_index()
    result.columns = [column, "Count"]

    return result


# ============================================
# SURVIVAL DATA VALIDATION
# ============================================


def _get_valid_survival_data(df):
    """
    Validate binary survival data.

    Expected values:
    1 = Survived
    0 = Did not survive

    Missing and invalid values are excluded.
    """

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None

    survival_column = next(
        (column for column in df.columns if str(column).strip().lower() == "survived"),
        None,
    )

    if survival_column is None:
        return None

    values = pd.to_numeric(df[survival_column], errors="coerce")

    valid_mask = values.isin([0, 1])

    if not valid_mask.any():
        return None

    valid_data = df.loc[valid_mask].copy()
    valid_data["_survival_value"] = values.loc[valid_mask].astype(int)

    return valid_data


# ============================================
# OVERALL SURVIVAL STATISTICS
# ============================================


def overall_survival_rate(df):
    """
    Calculate overall survival statistics.

    Returns total valid records, survived count,
    non-survived count and survival percentage.
    """

    valid_data = _get_valid_survival_data(df)

    if valid_data is None:
        return None

    total = len(valid_data)
    survived = int(valid_data["_survival_value"].sum())
    not_survived = total - survived

    return {
        "Total": total,
        "Survived": survived,
        "Not_Survived": not_survived,
        "Survival_Rate": round((survived / total) * 100, 2),
        "Excluded_Records": len(df) - total,
    }


# ============================================
# SURVIVAL RATE BY GROUP
# ============================================


def survival_rate_by_group(df, group_column):
    """
    Calculate survival statistics for each group.
    Invalid and missing survival values are excluded.
    """

    valid_data = _get_valid_survival_data(df)

    if valid_data is None:
        return None

    if group_column not in valid_data.columns:
        return None

    result = (
        valid_data.groupby(group_column, dropna=False)["_survival_value"]
        .agg(Total="count", Survived="sum", Survival_Rate="mean")
        .reset_index()
    )

    result["Not_Survived"] = result["Total"] - result["Survived"]

    result["Survival_Rate"] = (result["Survival_Rate"] * 100).round(2)

    return result


# ============================================
# NUMERICAL COLUMN SUMMARY
# ============================================


def numerical_summary(df):
    """Generate statistical summaries for numerical columns."""

    if df is None or df.empty:
        return None

    numerical_columns = df.select_dtypes(include="number").columns

    if len(numerical_columns) == 0:
        return None

    result = df[numerical_columns].describe().round(3).T.reset_index()

    result.rename(columns={"index": "Column"}, inplace=True)

    return result


# ============================================
# FIND HIGHEST GROUP VALUE
# ============================================


def highest_group_average(df, group_column, value_column):
    """Find the group with the highest average value."""

    result = groupwise_analysis(df, group_column, value_column)

    if result is None or result.empty:
        return None

    highest_row = result.loc[result["mean"].idxmax()]

    return {
        "group": highest_row[group_column],
        "value": highest_row["mean"],
        "table": result,
    }


# ============================================
# FIND LOWEST GROUP VALUE
# ============================================


def lowest_group_average(df, group_column, value_column):
    """Find the group with the lowest average value."""

    result = groupwise_analysis(df, group_column, value_column)

    if result is None or result.empty:
        return None

    lowest_row = result.loc[result["mean"].idxmin()]

    return {
        "group": lowest_row[group_column],
        "value": lowest_row["mean"],
        "table": result,
    }
