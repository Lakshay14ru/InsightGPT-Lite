
import pandas as pd


# ============================================
# ADVANCED DATASET ANALYTICS
# ============================================

def get_statistical_summary(df):

    numerical_df = df.select_dtypes(include="number")

    if numerical_df.empty:
        return None

    summary = numerical_df.describe().T

    # Missing value analysis
    summary["Missing"] = numerical_df.isnull().sum()
    summary["Missing %"] = (numerical_df.isnull().mean() * 100).round(2)

    # Distribution analysis
    summary["skew"] = numerical_df.skew()
    summary["kurtosis"] = numerical_df.kurt()

    return summary


# ============================================
# CORRELATION ANALYSIS
# ============================================

def get_correlation_matrix(df):

    numerical_df = df.select_dtypes(include="number")

    if numerical_df.shape[1] < 2:
        return None

    return numerical_df.corr()


# ============================================
# STRONGEST CORRELATIONS
# ============================================

def get_strong_correlations(df, threshold=0.5):

    if not 0 <= threshold <= 1:
        raise ValueError("Correlation threshold must be between 0 and 1.")

    correlation_matrix = get_correlation_matrix(df)

    if correlation_matrix is None:
        return []

    correlations = []
    columns = correlation_matrix.columns

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):

            column_1 = columns[i]
            column_2 = columns[j]

            correlation = correlation_matrix.loc[column_1, column_2]

            if pd.notna(correlation) and abs(correlation) >= threshold:
                correlations.append(
                    {
                        "Column 1": column_1,
                        "Column 2": column_2,
                        "Correlation": round(correlation, 3),
                    }
                )

    correlations.sort(
        key=lambda x: abs(x["Correlation"]),
        reverse=True
    )

    return correlations


# ============================================
# NUMERICAL COLUMN INSIGHTS
# ============================================

def get_column_insights(df):

    numerical_columns = df.select_dtypes(include="number").columns

    insights = []

    for column in numerical_columns:

        series = df[column].dropna()

        if series.empty:
            continue

        standard_deviation = series.std()

        if pd.isna(standard_deviation):
            standard_deviation = 0.0

        insights.append(
            {
                "Column": column,
                "Mean": round(series.mean(), 2),
                "Median": round(series.median(), 2),
                "Minimum": round(series.min(), 2),
                "Maximum": round(series.max(), 2),
                "Standard Deviation": round(standard_deviation, 2),
            }
        )

    return insights


# ============================================
# AUTOMATIC ANALYTICAL INSIGHTS
# ============================================

def generate_analytical_insights(df):

    insights = []

    numerical_columns = df.select_dtypes(include="number").columns

    # DATASET OVERVIEW

    total_rows = len(df)
    total_columns = len(df.columns)

    if total_rows > 0:
        insights.append(
            f"The dataset contains {total_rows:,} "
            f"records across {total_columns} columns."
        )

    # MISSING VALUE ANALYSIS

    missing_values = df.isnull().sum()
    total_missing = int(missing_values.sum())

    if total_missing == 0:

        insights.append("No missing values were detected in the dataset.")

    else:

        missing_columns = missing_values[missing_values > 0].sort_values(
            ascending=False
        )

        highest_missing_column = missing_columns.index[0]
        highest_missing_count = int(missing_columns.iloc[0])

        missing_percentage = round(
            (highest_missing_count / total_rows) * 100, 2
        )

        insights.append(
            f"'{highest_missing_column}' contains "
            f"{highest_missing_count:,} missing values "
            f"({missing_percentage}% of its records)."
        )

    # DUPLICATE ANALYSIS

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count == 0:

        insights.append("No duplicate records were detected.")

    else:

        duplicate_percentage = round(
            (duplicate_count / total_rows) * 100, 2
        )

        insights.append(
            f"{duplicate_count:,} duplicate records "
            f"were detected "
            f"({duplicate_percentage}% of the dataset)."
        )

    # NUMERICAL COLUMN ANALYSIS

    for column in numerical_columns:

        series = df[column].dropna()

        if series.empty:
            continue

        mean_value = series.mean()
        minimum_value = series.min()
        maximum_value = series.max()
        standard_deviation = series.std()

        # STATISTICAL SKEWNESS ANALYSIS

        if len(series) >= 3:

            skewness = series.skew()

            if pd.notna(skewness):

                if skewness > 0.5:
                    insights.append(
                        f"'{column}' has a right-skewed "
                        f"distribution (skewness: {skewness:.2f})."
                    )

                elif skewness < -0.5:
                    insights.append(
                        f"'{column}' has a left-skewed "
                        f"distribution (skewness: {skewness:.2f})."
                    )

        # HIGH VARIABILITY

        if mean_value != 0 and pd.notna(standard_deviation):

            coefficient_of_variation = abs(
                standard_deviation / mean_value
            )

            if coefficient_of_variation > 1:
                insights.append(
                    f"'{column}' shows high variability relative to its mean."
                )

        # RANGE ANALYSIS

        if minimum_value != maximum_value:

            insights.append(
                f"'{column}' ranges from "
                f"{minimum_value:.2f} to {maximum_value:.2f}."
            )

    # CORRELATION ANALYSIS

    strong_correlations = get_strong_correlations(df)

    if strong_correlations:

        strongest = strong_correlations[0]

        column_1 = strongest["Column 1"]
        column_2 = strongest["Column 2"]
        correlation = strongest["Correlation"]

        relationship = (
            "positive" if correlation >= 0 else "negative"
        )

        strength = abs(correlation)

        if strength >= 0.8:
            strength_text = "very strong"

        elif strength >= 0.6:
            strength_text = "strong"

        else:
            strength_text = "moderate"

        insights.append(
            f"'{column_1}' and '{column_2}' "
            f"show a {strength_text} "
            f"{relationship} correlation "
            f"({correlation:.3f})."
        )

    else:

        insights.append(
            "No strong correlations were detected between numerical variables."
        )

    # MOST VARIABLE NUMERICAL COLUMN

    if len(numerical_columns) > 0:

        standard_deviations = df[numerical_columns].std().dropna()

        if not standard_deviations.empty:

            highest_variability_column = standard_deviations.idxmax()
            highest_std = standard_deviations.max()

            insights.append(
                f"'{highest_variability_column}' "
                f"has the highest standard deviation "
                f"({highest_std:.2f}) among the "
                f"numerical columns."
            )

    # FINAL DATASET MESSAGE

    if len(numerical_columns) == 0:

        insights.append(
            "The dataset does not contain numerical "
            "columns, so advanced numerical analysis "
            "is limited."
        )

    else:

        insights.append(
            f"The dataset contains "
            f"{len(numerical_columns)} numerical "
            f"columns available for statistical "
            f"analysis."
        )

    return insights


# ============================================
# IQR-BASED OUTLIER DETECTION
# ============================================

def get_outlier_analysis(df):

    numerical_columns = df.select_dtypes(include="number").columns

    outlier_results = []

    for column in numerical_columns:

        series = df[column].dropna()

        if len(series) < 4:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        # HANDLE ZERO IQR USING MAD

        if iqr == 0:

            median = series.median()
            mad = (series - median).abs().median()

            if mad == 0:

                lower_bound = median
                upper_bound = median

                outliers = series[series != median]

            else:

                lower_bound = median - (3.5 * mad / 0.6745)
                upper_bound = median + (3.5 * mad / 0.6745)

                modified_z_score = (
                    0.6745 * (series - median).abs() / mad
                )

                outliers = series[modified_z_score > 3.5]

        # NORMAL IQR METHOD

        else:

            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)

            outliers = series[
                (series < lower_bound) | (series > upper_bound)
            ]

        # OUTLIER SUMMARY

        if not outliers.empty:

            outlier_count = len(outliers)

            outlier_percentage = (
                outlier_count / len(series)
            ) * 100

            outlier_results.append(
                {
                    "Column": column,
                    "Outlier Count": outlier_count,
                    "Outlier Percentage": round(outlier_percentage, 2),
                    "Lower Bound": round(lower_bound, 2),
                    "Upper Bound": round(upper_bound, 2),
                }
            )

    return outlier_results
