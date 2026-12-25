import hashlib
import re

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.advanced_analytics import (
    generate_analytical_insights,
    get_column_insights,
    get_correlation_matrix,
    get_statistical_summary,
    get_strong_correlations,
)
from utils.ai_analytics import generate_ai_dataset_summary
from utils.ai_cleaning import generate_cleaning_recommendations
from utils.ai_context import generate_dataset_context
from utils.ai_engine import ask_gemini
from utils.analytics import (
    advanced_eda,
    correlation_matrix,
    dataset_health_score,
    dataset_summary,
    detect_outliers,
    generate_eda_summary,
)
from utils.automatic_insights import (
    calculate_dataset_health,
    generate_ai_executive_summary,
    generate_automatic_insights,
)
from utils.chroma_db import search_chunks, store_chunks
from utils.data_quality import calculate_data_quality
from utils.embedding_model import create_embeddings
from utils.filtering import filter_dataframe
from utils.hybrid_rag import index_dataframe, retrieve_dataframe_context
from utils.preprocessing import fill_missing_values, remove_duplicates

# ============================================================
# IMPORTS
# ============================================================
from utils.question_classifier import classify_question
from utils.question_intent import detect_question_intent
from utils.rag_pipeline import split_text
from utils.report_generator import generate_report
from utils.statistical_analysis import (
    groupwise_analysis,
    overall_survival_rate,
    survival_rate_by_group,
)
from utils.statistical_question import (
    detect_groupwise_question,
    detect_survival_question,
)
from utils.visualization import (
    create_bar_chart,
    create_box_plot,
    create_histogram,
    create_line_chart,
    create_pie_chart,
    create_scatter,
)

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(page_title="InsightGPT Lite", page_icon="📊", layout="wide")


# INSIGHTGPT PHASE 3 DESIGN SYSTEM

st.markdown("""
<style>
:root {
    --ig-bg: #0b1120;
    --ig-panel: #111c30;
    --ig-border: #263750;
    --ig-text: #e5edf8;
    --ig-muted: #91a4bd;
    --ig-cyan: #22d3ee;
}

.stApp {
    background: radial-gradient(ellipse at 15% 0%, rgba(34,211,238,.07), transparent 35%),
                linear-gradient(145deg, #0b1120, #0d1729 55%, #101b30);
    color: var(--ig-text);
}

[data-testid="stHeader"] {
    background: rgba(11,17,32,.85);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101b30, #0b1425);
    border-right: 1px solid var(--ig-border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #f1f7ff !important;
    letter-spacing: -.035em;
}

h1 {
    font-weight: 750 !important;
}

p, label, .stMarkdown {
    color: var(--ig-text);
}

[data-testid="stCaptionContainer"] {
    color: var(--ig-muted);
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #15243a, #101c30);
    border: 1px solid var(--ig-border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 8px 24px rgba(0,0,0,.16);
}

[data-testid="stMetricLabel"] {
    color: var(--ig-muted);
}

[data-testid="stMetricValue"] {
    color: var(--ig-cyan);
    font-weight: 750;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid var(--ig-border);
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: var(--ig-muted);
    border-radius: 9px 9px 0 0;
    padding: 12px 18px;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: var(--ig-cyan) !important;
    border-bottom: 2px solid var(--ig-cyan) !important;
}

.stButton > button, .stDownloadButton > button {
    background: linear-gradient(110deg, #0891b2, #0284c7);
    color: white;
    border: 1px solid rgba(34,211,238,.35);
    border-radius: 9px;
    font-weight: 650;
    transition: all .2s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(110deg, #06b6d4, #0ea5e9);
    border-color: var(--ig-cyan);
    color: white;
    transform: translateY(-1px);
}

input, textarea, [data-baseweb="select"] > div {
    background-color: #111e32 !important;
    border-color: var(--ig-border) !important;
    color: var(--ig-text) !important;
    border-radius: 9px !important;
}

[data-testid="stFileUploader"] {
    background: #111e32;
    border: 1px dashed #3b5876;
    border-radius: 13px;
    padding: 12px;
}

[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--ig-border);
    border-radius: 11px;
    overflow: hidden;
}

[data-testid="stExpander"] {
    background: rgba(17,28,48,.78);
    border: 1px solid var(--ig-border);
    border-radius: 11px;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: var(--ig-border);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--ig-border);
    border-radius: 13px;
}

footer {
    visibility: hidden;
}

@media (max-width: 768px) {
    .block-container {
        padding: 1rem 1rem 2rem;
    }

    h1 {
        font-size: 1.8rem !important;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 9px 10px;
    }
}
</style>
""", unsafe_allow_html=True)



# ============================================================
# DATASET FINGERPRINT
# ============================================================


def _dataset_fingerprint(dataframe):

    if dataframe is None:
        return None

    try:
        payload = pd.util.hash_pandas_object(dataframe, index=True).values.tobytes()

        payload += "||".join(
            f"{c}:{dataframe[c].dtype}" for c in dataframe.columns
        ).encode("utf-8", errors="ignore")

        return hashlib.md5(payload).hexdigest()

    except Exception:  # noqa: BLE001 - fallback to CSV fingerprinting
        try:
            return hashlib.md5(
                dataframe.to_csv(index=True).encode("utf-8", errors="ignore")
            ).hexdigest()

        except Exception:  # noqa: BLE001 - return None if both fingerprint methods fail
            return None


# ============================================================
# AI RESPONSE CLEANING
# ============================================================


def _clean_ai_response(text):

    if text is None:
        return ""

    cleaned = str(text)

    # Remove localhost SVG artifacts that sometimes appear
    # after Streamlit markdown rendering/copying.
    cleaned = re.sub(
        r"\[svg\]\(http://localhost:[^)]+\)", "", cleaned, flags=re.IGNORECASE
    )

    cleaned = re.sub(
        r"\[svg\]\([^)]*localhost[^)]*\)", "", cleaned, flags=re.IGNORECASE
    )

    # Remove accidental empty markdown links
    cleaned = re.sub(r"\[\]\([^)]*\)", "", cleaned)

    # Remove excessive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


# ============================================================
# AI SUMMARY SANITIZATION
# ============================================================


def _sanitize_ai_executive_summary(text, dataframe):

    if not text:
        return text

    cleaned = _clean_ai_response(text)

    if dataframe is None or dataframe.empty:
        return cleaned

    for column in dataframe.columns:
        missing = int(dataframe[column].isna().sum())

        if missing == 0:
            continue

        total = len(dataframe)

        percentage = missing / total * 100 if total else 0

        percentage_text = f"{percentage:.1f}%"

        patterns = [
            rf"{re.escape(percentage_text)}\s+of\s+the\s+(?:entire\s+)?dataset",
            rf"{re.escape(percentage_text)}\s+of\s+the\s+data",
        ]

        for pattern in patterns:
            cleaned = re.sub(
                pattern,
                f"{percentage_text} of the `{column}` column values",
                cleaned,
                flags=re.IGNORECASE,
            )

    return cleaned.strip()


# ============================================================
# GROUP-WISE QUESTION FALLBACK
# ============================================================


def _detect_groupwise_question_fallback(question, dataframe):
    """
    Detect group-wise questions using the actual
    columns present in the uploaded dataset.
    """

    import re

    if dataframe is None or dataframe.empty:
        return {"is_groupwise": False, "group_column": None, "value_column": None}

    q = str(question).lower().strip()
    q = q.replace("_", " ")

    # Find categorical and numerical columns dynamically.
    categorical_columns = dataframe.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_columns = dataframe.select_dtypes(include="number").columns.tolist()

    group_column = None
    value_column = None

    # Normalize column names for matching.
    def normalize(name):
        return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()

    normalized_question = normalize(q)

    # ------------------------------------------------
    # 1. Detect the grouping column
    # ------------------------------------------------

    group_candidates = []

    # Handle common synonyms only when the column exists.
    aliases = {
        "gender": ["sex", "gender"],
        "sex": ["sex", "gender"],
        "female": ["sex", "gender"],
        "male": ["sex", "gender"],
        "women": ["sex", "gender"],
        "men": ["sex", "gender"],
        "class": ["class", "pclass"],
        "city": ["city", "location"],
        "country": ["country"],
        "department": ["department", "dept"],
    }

    for column in categorical_columns:
        normalized_column = normalize(column)

        if normalized_column and normalized_column in normalized_question:
            group_candidates.append(column)

    if not group_candidates:
        for keyword, possible_names in aliases.items():
            if keyword in normalized_question:
                for column in categorical_columns:
                    if normalize(column) in possible_names:
                        group_candidates.append(column)

                if group_candidates:
                    break

    if len(group_candidates) == 1:
        group_column = group_candidates[0]

    # ------------------------------------------------
    # 2. Detect the numerical column to analyze
    # ------------------------------------------------

    value_candidates = []

    for column in numerical_columns:
        normalized_column = normalize(column)

        if normalized_column and normalized_column in normalized_question:
            value_candidates.append(column)

    # Support common terms without assuming fixed columns.
    value_aliases = {
        "age": ["age"],
        "fare": ["fare", "ticket price", "price"],
        "grade": ["grade", "score", "marks"],
        "salary": ["salary", "income", "wage"],
    }

    if not value_candidates:
        for keyword, terms in value_aliases.items():
            if keyword in normalized_question:
                for column in numerical_columns:
                    if normalize(column) in terms:
                        value_candidates.append(column)

                if value_candidates:
                    break

    if len(value_candidates) == 1:
        value_column = value_candidates[0]

    # ------------------------------------------------
    # 3. Decide whether this is a group-wise question
    # ------------------------------------------------

    groupwise_keywords = [
        "by",
        "among",
        "between",
        "each",
        "per",
        "compare",
        "highest average",
        "lowest average",
        "average for",
        "average by",
        "mean by",
        "group",
    ]

    is_groupwise = (
        group_column is not None
        and value_column is not None
        and any(word in normalized_question for word in groupwise_keywords)
    )

    return {
        "is_groupwise": is_groupwise,
        "group_column": group_column,
        "value_column": value_column,
    }


# ============================================================
# DIRECT STATISTICAL CONTEXT
# ============================================================


def _build_relevant_statistical_context(
    question, dataframe, groupwise_info, survival_info, intent
):

    context_parts = []

    # ========================================================
    # GROUP-WISE
    # ========================================================

    if intent == "groupwise" and groupwise_info.get("is_groupwise", False):
        group_column = groupwise_info.get("group_column")

        value_column = groupwise_info.get("value_column")

        if group_column in dataframe.columns and value_column in dataframe.columns:
            try:
                result = groupwise_analysis(dataframe, group_column, value_column)

                if result is not None and not result.empty:
                    context_parts.append(
                        "GROUP-WISE RESULT:\n" + result.to_string(index=False)
                    )

            except Exception as e:  # noqa: BLE001 - keep analytics fallback available
                context_parts.append(f"GROUP-WISE ANALYSIS ERROR:\n{e}")

    # ========================================================
    # SURVIVAL
    # ========================================================

    elif intent == "survival":
        if survival_info.get("is_survival", False):
            try:
                survival_mode = survival_info.get("mode")
                survival_group = survival_info.get("group_column")

                if survival_mode == "overall":
                    result = overall_survival_rate(dataframe)

                    if result is not None:
                        context_parts.append(
                            "OVERALL SURVIVAL RATE RESULT:\n"
                            + "\n".join(
                                f"{key}: {value}" for key, value in result.items()
                            )
                        )

                elif (
                    survival_mode == "groupwise" and survival_group in dataframe.columns
                ):
                    result = survival_rate_by_group(dataframe, survival_group)

                    if result is not None and not result.empty:
                        context_parts.append(
                            "GROUPWISE SURVIVAL RATE RESULT:\n"
                            + result.to_string(index=False)
                        )

            except Exception as e:  # noqa: BLE001 - keep survival fallback available
                context_parts.append(f"SURVIVAL ANALYSIS ERROR:\n{e}")
    # ========================================================
    # OUTLIERS
    # ========================================================

    elif intent == "outlier":
        try:
            results = detect_outliers(dataframe)

            if results:
                outlier_rows = []

                for column, result in results.items():
                    outlier_rows.append(
                        {
                            "Column": column,
                            "Outliers": result.get("Outliers", 0),
                            "Outlier Percentage": result.get("Outlier Percentage", 0),
                        }
                    )

                if outlier_rows:
                    context_parts.append(
                        "OUTLIER RESULTS:\n"
                        + pd.DataFrame(outlier_rows).to_string(index=False)
                    )

        except Exception as e:  # noqa: BLE001 - keep outlier fallback available
            context_parts.append(f"OUTLIER ANALYSIS ERROR:\n{e}")

    # ========================================================
    # CORRELATION
    # ========================================================

    elif intent == "correlation":
        try:
            corr = get_correlation_matrix(dataframe)

            if corr is not None:
                context_parts.append(
                    "CORRELATION MATRIX:\n" + corr.round(3).to_string()
                )

                try:
                    strong = get_strong_correlations(dataframe)

                    if strong:
                        context_parts.append(
                            "STRONG CORRELATIONS:\n"
                            + pd.DataFrame(strong).to_string(index=False)
                        )

                except Exception as e:  # noqa: BLE001
                    context_parts.append(f"STRONG CORRELATION ANALYSIS ERROR:\n{e}")

        except Exception as e:  # noqa: BLE001 - preserve correlation matrix fallback
            context_parts.append(f"CORRELATION ANALYSIS ERROR:\n{e}")

    # ========================================================
    # MISSING VALUES
    # ========================================================

    elif intent == "missing":
        total_values = dataframe.shape[0] * dataframe.shape[1]

        missing_values = int(dataframe.isna().sum().sum())

        percentage = missing_values / total_values * 100 if total_values else 0

        context_parts.append(
            "MISSING VALUE RESULT:\n"
            f"Missing values: {missing_values}\n"
            f"Missing percentage: {percentage:.2f}%"
        )

    # ========================================================
    # DUPLICATES
    # ========================================================

    elif intent == "duplicate":
        duplicates = int(dataframe.duplicated().sum())

        context_parts.append(f"DUPLICATE RESULT:\nDuplicate records: {duplicates}")

    # ========================================================
    # AGE
    # ========================================================

    elif intent == "age":
        age_column = None

        for column in dataframe.columns:
            if column.lower() == "age":
                age_column = column
                break

        if age_column:
            series = pd.to_numeric(dataframe[age_column], errors="coerce")

            context_parts.append(
                "AGE RESULT:\n"
                f"Average age: {series.mean():.3f}\n"
                f"Minimum age: {series.min():.3f}\n"
                f"Maximum age: {series.max():.3f}"
            )

    # ========================================================
    # AVERAGE
    # ========================================================

    elif intent == "average":
        numerical_columns = dataframe.select_dtypes(include=["number"]).columns

        averages = {}

        for column in numerical_columns:
            averages[column] = round(dataframe[column].mean(), 3)

        context_parts.append(
            "AVERAGE RESULTS:\n"
            + "\n".join(f"{column}: {value}" for column, value in averages.items())
        )

    # ========================================================
    # MEDIAN
    # ========================================================

    elif intent == "median":
        numerical_columns = dataframe.select_dtypes(include=["number"]).columns

        medians = {}

        for column in numerical_columns:
            medians[column] = round(dataframe[column].median(), 3)

        context_parts.append(
            "MEDIAN RESULTS:\n"
            + "\n".join(f"{column}: {value}" for column, value in medians.items())
        )

    # ========================================================
    # COUNT
    # ========================================================

    elif intent == "count":
        context_parts.append(
            f"COUNT RESULTS:\nRows: {len(dataframe)}\nColumns: {len(dataframe.columns)}"
        )

    # ========================================================
    # MINIMUM
    # ========================================================

    elif intent == "minimum":
        numerical_columns = dataframe.select_dtypes(include=["number"]).columns

        values = {}

        for column in numerical_columns:
            values[column] = dataframe[column].min()

        context_parts.append(
            "MINIMUM RESULTS:\n"
            + "\n".join(f"{column}: {value}" for column, value in values.items())
        )

    # ========================================================
    # MAXIMUM
    # ========================================================

    elif intent == "maximum":
        numerical_columns = dataframe.select_dtypes(include=["number"]).columns

        values = {}

        for column in numerical_columns:
            values[column] = dataframe[column].max()

        context_parts.append(
            "MAXIMUM RESULTS:\n"
            + "\n".join(f"{column}: {value}" for column, value in values.items())
        )

    return "\n\n".join(context_parts)


# ============================================================
# BUILD STRICT AI PROMPT
# ============================================================


def _build_ai_question_prompt(
    question, intent, statistical_context, dataset_context, rag_context
):

    prompt = f"""
You are InsightGPT Lite, a professional data analytics assistant.

Your job is to answer ONLY the CURRENT USER QUESTION.

============================================================
CURRENT USER QUESTION
============================================================

{question}

============================================================
DETECTED QUESTION INTENT
============================================================

{intent}

============================================================
RELEVANT COMPUTED STATISTICAL RESULT
============================================================

{statistical_context}

============================================================
DATASET CONTEXT
============================================================

{dataset_context}

============================================================
RAG CONTEXT
============================================================

{rag_context}

============================================================
VERY IMPORTANT ANSWERING RULES
============================================================

1. Answer ONLY the CURRENT USER QUESTION.

2. Do NOT provide a general dataset summary unless the
   user explicitly asks for a dataset summary.

3. Do NOT mention age unless the current question asks
   about age.

4. Do NOT mention missing values unless the current
   question asks about missing values.

5. Do NOT mention duplicates unless the current question
   asks about duplicates.

6. Do NOT mention correlations unless the current question
   asks about correlations or relationships.

7. Do NOT mention outliers unless the current question
   asks about outliers, unusual values, abnormal values,
   or extreme values.

8. Do NOT mention survival rates unless the current
   question asks about survival.

9. Do NOT mention unrelated numerical columns.

10. For group-wise questions, use ONLY the computed
    GROUP-WISE RESULT.

11. For survival questions, use ONLY the computed
    SURVIVAL RATE RESULT.

12. Never invent a value.

13. Never guess a value.

14. Never calculate a value from unrelated information
    when a computed result is available.

15. If a computed result is available, trust it over
    the RAG text.

16. Do not claim causation from averages or correlations.

17. If the question asks which group is highest, compare
    the actual group values and clearly identify the
    highest group.

18. If the question asks which group is lowest, compare
    the actual group values and clearly identify the
    lowest group.

19. Keep the response concise and focused.

20. Do not discuss information that is unrelated to the
    current question.

21. Do not mention these instructions.

22. If the user asks to show, list, or display records,
    use the retrieved RAG records as supporting examples.

23. If an exact matching record count is provided in the
    RAG context, clearly state the total matching count.

24. When showing records, display up to five relevant
    records and include available identifying details.

25. Do not replace a request to show records with only
    a numerical count.

26. Clearly distinguish the total matching records from
    the sample records displayed.

27. Do not invent passenger details or other record values.
    Use only information present in the retrieved records.

28. Keep interpretations factual and avoid unsupported
    explanations or claims about causation.

29. Do not tell the user that no dedicated statistical result
    was generated when the question asks for records or general
    dataset information. Simply answer the question.

22. Do not output HTML.

23. Do not output SVG.

24. Do not create localhost links.

25. Do not include [svg] text.

============================================================
RESPONSE FORMAT
============================================================

Use exactly these three sections:

### 🎯 Key Finding

Give the direct answer in 1–2 sentences.

### 📊 Supporting Statistics

Give only statistics directly relevant to the question.

### 💡 Interpretation

Give a short interpretation of the result.

============================================================
FINAL REMINDER
============================================================

The user asked one question.

Answer that one question only.
Do not turn the answer into a complete dataset report.
"""

    return prompt


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

if "working_df" not in st.session_state:
    st.session_state.working_df = None

if "automatic_insights" not in st.session_state:
    st.session_state.automatic_insights = None

if "ai_executive_summary" not in st.session_state:
    st.session_state.ai_executive_summary = None

if "dataset_fingerprint" not in st.session_state:
    st.session_state.dataset_fingerprint = None

if "rag_fingerprint" not in st.session_state:
    st.session_state.rag_fingerprint = None

if "rag_chunks" not in st.session_state:
    st.session_state.rag_chunks = []

if "rag_embeddings" not in st.session_state:
    st.session_state.rag_embeddings = None


# ============================================================
# TITLE
# ============================================================

st.title("📊 InsightGPT Lite")

st.subheader("AI-Powered Data Analytics and RAG Platform")


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Dashboard", "🧹 Cleaning", "📈 Visualizations", "🤖 AI Insights"]
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("""
# InsightGPT Lite
<span style="color:#22d3ee; font-size:12px; font-weight:700; letter-spacing:1.5px;">
INTELLIGENT DATA ANALYTICS
</span>
""", unsafe_allow_html=True)

st.sidebar.caption(
    "Explore data. Discover patterns. Generate insights."
)

st.sidebar.divider()

st.sidebar.markdown("### Platform Overview")

st.sidebar.markdown(
    """
    <div style="
        background: linear-gradient(135deg, #15243a, #101c30);
        border: 1px solid #263750;
        border-radius: 12px;
        padding: 14px;
        margin-bottom: 12px;
    ">
        <div style="color:#22d3ee;font-size:12px;font-weight:700;">
            PLATFORM STATUS
        </div>
        <div style="color:#e5edf8;font-size:15px;font-weight:600;margin-top:6px;">
            Ready for Analysis
        </div>
        <div style="color:#91a4bd;font-size:12px;margin-top:4px;">
            AI-powered analytics workspace
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("### Workspace Features")

st.sidebar.markdown(
    """
    **DATA MANAGEMENT**
    - CSV Dataset Upload
    - Dataset Preview
    - Data Cleaning
    - Dataset Filtering

    **DATA ANALYTICS**
    - Interactive Visualizations
    - Statistical Analysis
    - Dataset Health Assessment
    - PDF Report Generation

    **AI INTELLIGENCE**
    - AI-Powered Insights
    - Gemini Integration
    - Hybrid RAG Retrieval
    - ChromaDB Vector Search
    """
)

st.sidebar.divider()

st.sidebar.caption("InsightGPT Lite | Data Analytics Platform")
st.sidebar.caption("BCA Data Science Project")


# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])


if uploaded_file is not None:
    # ========================================================
    # LOAD DATASET
    # ========================================================

    try:
        uploaded_file.seek(0)

        uploaded_df = pd.read_csv(uploaded_file)

    except (
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeDecodeError,
        OSError,
        ValueError,
    ) as e:
        st.error("Unable to read the uploaded CSV file.")

        st.exception(e)

        st.stop()

    # ========================================================
    # BASIC VALIDATION
    # ========================================================

    if uploaded_df is None:
        st.error("The uploaded dataset could not be loaded.")

        st.stop()

    if uploaded_df.empty:
        st.warning("The uploaded CSV file is empty.")

        st.stop()

    current_fingerprint = _dataset_fingerprint(uploaded_df)

    # ========================================================
    # NEW DATASET DETECTED
    # ========================================================

    if st.session_state.dataset_fingerprint != current_fingerprint:
        st.session_state.dataset_fingerprint = current_fingerprint

        st.session_state.working_df = uploaded_df.copy()

        st.session_state.automatic_insights = None

        st.session_state.ai_executive_summary = None

        st.session_state.rag_fingerprint = None

        st.session_state.rag_chunks = []

        st.session_state.rag_embeddings = None

    # ========================================================
    # SAFE WORKING DATASET INITIALIZATION
    # ========================================================

    working_df = st.session_state.get("working_df", None)

    if working_df is None or not isinstance(working_df, pd.DataFrame):
        st.session_state.working_df = uploaded_df.copy()

        working_df = st.session_state.working_df

    # ========================================================
    # FINAL SAFETY CHECK
    # ========================================================

    if working_df is None:
        st.error("Working dataset could not be initialized.")

        st.stop()

    if not isinstance(working_df, pd.DataFrame):
        st.error("Working dataset is not a valid pandas DataFrame.")

        st.stop()

    if working_df.empty:
        st.warning("The current working dataset contains no rows.")

        st.stop()

    # ========================================================
    # SAFE COPY
    # ========================================================

    df = working_df.copy()

    # ========================================================
    # DATASET ANALYSIS
    # ========================================================

    try:
        summary = dataset_summary(df)

        outlier_results = detect_outliers(df)

        quality = calculate_data_quality(df, outlier_results)

        health_score = dataset_health_score(df)

        eda = advanced_eda(df)

        correlation = correlation_matrix(df)

        eda_summary = generate_eda_summary(df, summary, health_score, outlier_results)

    except Exception as e:  # noqa: BLE001 - report analysis failures and stop safely
        st.error("Dataset analysis failed.")

        st.exception(e)

        st.stop()

    st.success("File uploaded successfully!")

    # ========================================================
    # RAG PIPELINE
    # ========================================================

    current_working_fingerprint = _dataset_fingerprint(df)

    # Build the separate hybrid RAG index for the active dataset.
    if st.session_state.get("hybrid_rag_fingerprint") != current_working_fingerprint:
        try:
            indexed_count = index_dataframe(df, current_working_fingerprint)
            st.session_state.hybrid_rag_fingerprint = current_working_fingerprint
            st.session_state.hybrid_rag_indexed_count = indexed_count
        except Exception as e:  # noqa: BLE001
            st.warning("Hybrid RAG indexing could not be completed.")
            st.exception(e)

    if st.session_state.rag_fingerprint != current_working_fingerprint:
        try:
            dataset_text = df.to_string(index=False)

            chunks = split_text(dataset_text)

            embeddings = None

            if chunks:
                embeddings = create_embeddings(chunks)

                store_chunks(chunks, embeddings, current_working_fingerprint)

            st.session_state.rag_chunks = chunks

            st.session_state.rag_embeddings = embeddings

            st.session_state.rag_fingerprint = current_working_fingerprint

        except Exception as e:  # noqa: BLE001 - allow dashboard to continue without RAG
            st.warning("RAG processing could not be completed.")

            st.exception(e)

            chunks = []

            embeddings = None

    else:
        chunks = st.session_state.get("rag_chunks", [])

        embeddings = st.session_state.get("rag_embeddings", None)

    # ============================================================
    # TAB 1 - DASHBOARD
    # ============================================================

    with tab1:
        if chunks:
            st.success("Chunks stored in ChromaDB successfully!")

        # ========================================================
        # ========================================================
        # RAG PROCESSING
        # ========================================================

        if chunks:
            rag_col1, rag_col2 = st.columns(2)

            with rag_col1:
                st.metric("Text Chunks", len(chunks))

            with rag_col2:
                embedding_dimensions = (
                    embeddings.shape[1]
                    if embeddings is not None and len(embeddings.shape) > 1
                    else 0
                )
                st.metric("Embedding Dimensions", embedding_dimensions)

            with st.expander("View Sample RAG Chunk"):
                st.code(chunks[0][:1000], language="text")
        elif embeddings is None:
            st.warning("RAG embeddings are not available.")

        # ========================================================
        # DATASET PREVIEW
        # ========================================================

        with st.expander("Preview Uploaded Dataset"):
            st.dataframe(df.head())

        # ========================================================
        # ========================================================
        # COMPACT DATASET OVERVIEW
        # ========================================================

        st.write("## Dataset Overview")

        metric_cols = st.columns(3)

        metric_cols[0].metric("Total Rows", f"{summary['Rows']:,}")
        metric_cols[1].metric("Total Columns", summary["Columns"])
        metric_cols[2].metric("Missing Values", f"{summary['Missing Values']:,}")

        metric_cols = st.columns(3)

        metric_cols[0].metric("Duplicate Records", f"{summary['Duplicate Records']:,}")
        metric_cols[1].metric("Numerical Columns", summary["Numerical Columns"])
        metric_cols[2].metric("Categorical Columns", summary["Categorical Columns"])

        quality_cols = st.columns(3)

        quality_cols[0].metric("Data Quality", f"{quality['quality_score']}%")
        quality_cols[1].metric("Health Score", f"{health_score}%")
        quality_cols[2].metric("Dataset Status", quality["overall_status"])

        st.progress(max(0, min(quality["quality_score"] / 100, 1)))

        with st.expander("View Detailed Data Quality Report"):
            quality_data = {
                "Data Quality Check": ["Missing Values", "Duplicate Records"],
                "Status": [quality["missing_status"], quality["duplicate_status"]],
                "Severity": [quality["missing_severity"], quality["duplicate_severity"]],
                "Percentage": [
                    f"{quality['missing_percentage']}%",
                    f"{quality['duplicate_percentage']}%",
                ],
            }

            st.dataframe(quality_data, hide_index=True)

            st.write(f"**Numerical Columns:** {quality['numerical_columns']}")
            st.write(f"**Categorical Columns:** {quality['categorical_columns']}")

            if quality["quality_score"] >= 90:
                st.success("The dataset has excellent overall quality.")
            elif quality["quality_score"] >= 75:
                st.success("The dataset has good quality with minor issues.")
            elif quality["quality_score"] >= 50:
                st.warning("The dataset needs cleaning before deeper analysis.")
            else:
                st.error("The dataset requires significant cleaning.")

            st.write("**Dataset Health Assessment**")
            st.progress(max(0, min(health_score / 100, 1)))

            if health_score >= 90:
                st.success("Excellent Dataset")
            elif health_score >= 75:
                st.info("Good Dataset")
            elif health_score >= 50:
                st.warning("Dataset Needs Cleaning")
            else:
                st.error("Poor Dataset")

        with st.expander("View Data Cleaning Recommendations"):
            if summary["Missing Values"] > 0:
                st.write("Fill missing values.")

            if summary["Duplicate Records"] > 0:
                st.write("? Remove duplicate records.")

            if summary["Missing Values"] == 0 and summary["Duplicate Records"] == 0:
                st.write("Dataset is clean and ready for analysis.")

        # ========================================================
        # AUTOMATED EDA
        # ========================================================

        st.write("## 🧠 Automated EDA Summary")

        st.info(eda_summary)

        # ========================================================
        # AI DATASET SUMMARY
        # ========================================================

        st.write("## 🤖 AI Dataset Summary")

        if st.button("✨ Generate AI Dataset Summary", key="ai_dataset_summary"):
            with st.spinner("AI is analyzing your dataset..."):
                ai_prompt = generate_ai_dataset_summary(df, summary, eda_summary)

                ai_response = ask_gemini(ai_prompt)

            st.write("### 🧠 AI Analysis")

            st.success(_clean_ai_response(ai_response))

        # ========================================================
        with st.expander('Advanced EDA, Outliers & Correlation Analysis', expanded=False):
            # ADVANCED EDA
            # ========================================================

            st.write("## 📈 Advanced EDA")

            st.write("### Unique Values")

            st.dataframe(eda["Unique Values"])

            st.write("### Missing Percentage")

            st.dataframe(eda["Missing Percentage"])

            st.write("### Data Types")

            st.dataframe(eda["Data Types"])

            # ========================================================
            # OUTLIER ANALYSIS
            # ========================================================

            st.write("## 📦 Outlier Analysis")

            if outlier_results:
                outlier_table = []

                for column, result in outlier_results.items():
                    outlier_table.append(
                        {
                            "Column": column,
                            "Q1": result["Q1"],
                            "Q3": result["Q3"],
                            "IQR": result["IQR"],
                            "Outliers": result["Outliers"],
                            "Outlier %": result["Outlier Percentage"],
                        }
                    )

                outlier_df = pd.DataFrame(outlier_table)

                st.dataframe(outlier_df)

            else:
                st.info("No numerical columns available for outlier analysis.")

            # ========================================================
                st.write("### Dataset Information")

                col1, col2, col3 = st.columns(3)

                col1.metric("Rows", df.shape[0])

                col2.metric("Columns", df.shape[1])

                col3.metric("Missing Values", df.isnull().sum().sum())

                # ========================================================
                # DATA TYPES
                # ========================================================

                st.write("### Column Data Types")

                st.dataframe(df.dtypes.astype(str))

                # ========================================================
            # AUTOMATIC DATASET INSIGHTS
            # ========================================================

            st.write("## 💡 Automatic Dataset Insights")

            st.caption(
                "Automatically generated analytical observations from the uploaded dataset."
            )

            if st.button("✨ Generate Automatic Insights", key="automatic_insights_button"):
                with st.spinner("Analyzing dataset..."):
                    automatic_outliers = detect_outliers(df)

                    st.session_state.automatic_insights = generate_automatic_insights(
                        df, summary=summary, outlier_results=automatic_outliers
                    )

                    st.session_state.ai_executive_summary = None

            # ========================================================
            # DISPLAY AUTOMATIC INSIGHTS
            # ========================================================

            if st.session_state.automatic_insights is not None:
                automatic_insights = st.session_state.automatic_insights

                dataset_health = calculate_dataset_health(automatic_insights)

                st.success("Automatic dataset analysis completed!")

                # ====================================================
                # DATASET OVERVIEW
                # ====================================================

                st.write("### 📊 Dataset Overview")

                dataset_info = automatic_insights["dataset"]

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Total Rows", f"{dataset_info['rows']:,}")

                with col2:
                    st.metric("Total Columns", dataset_info["columns"])

                st.info(dataset_info["message"])

                # ====================================================
                # DATA QUALITY
                # ====================================================

                st.write("### ⚠️ Data Quality")

                quality_info = automatic_insights["data_quality"]

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Missing Values", f"{quality_info['missing_count']:,}")

                with col2:
                    st.metric("Duplicate Records", f"{quality_info['duplicates']:,}")

                with st.container(border=True):
                    st.markdown("#### Missing Data")

                    st.write(quality_info["missing_message"])

                    st.markdown("#### Duplicate Records")

                    st.write(quality_info["duplicate_message"])

                # ====================================================
                # COLUMN ANALYSIS

                column_info = automatic_insights["columns"]

                with st.expander("Column Analysis", expanded=False):
                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric("Numerical Columns", column_info["numerical_count"])

                    with col2:
                        st.metric("Categorical Columns", column_info["categorical_count"])

                # OUTLIER ANALYSIS

                outlier_info = automatic_insights["outliers"]

                with st.expander("Outlier Analysis", expanded=False):
                    if outlier_info["column"]:
                        st.markdown(
                            f"**Highest Outlier Count:** `{outlier_info['column']}`"
                        )
                        st.metric("Potential Outliers", f"{outlier_info['count']:,}")
                        st.write(outlier_info["message"])
                    else:
                        st.success(outlier_info["message"])

                # CORRELATION

                correlation_info = automatic_insights["correlation"]

                with st.expander("Correlation Analysis", expanded=False):
                    if correlation_info["column_a"]:
                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.metric("Column 1", correlation_info["column_a"])

                        with col2:
                            st.metric("Column 2", correlation_info["column_b"])

                        with col3:
                            st.metric("Correlation", correlation_info["value"])

                        st.write(correlation_info["message"])
                    else:
                        st.info(correlation_info["message"])

                # KEY FINDINGS
                # ====================================================

                st.write("### 🎯 Key Findings")

                with st.container(border=True):
                    st.markdown(f"""
    **Dataset:** {dataset_info["rows"]:,} rows ×
    {dataset_info["columns"]} columns

    **Missing Data:**
    {quality_info["missing_message"]}

    **Duplicates:**
    {quality_info["duplicate_message"]}

    **Outliers:**
    {outlier_info["message"]}

    **Correlation:**
    {correlation_info["message"]}
    """)

                # ====================================================
                # AI EXECUTIVE SUMMARY
                # ====================================================

                st.write("### 🧠 AI Executive Summary")

                st.caption(
                    "Gemini converts the computed statistical "
                    "findings into a concise analytical summary."
                )

                if st.button(
                    "✨ Generate AI Executive Summary", key="ai_executive_summary_button"
                ):
                    with st.spinner("Generating AI executive summary..."):
                        generated_summary = generate_ai_executive_summary(
                            df, automatic_insights, ask_gemini
                        )

                        st.session_state.ai_executive_summary = (
                            _sanitize_ai_executive_summary(generated_summary, df)
                        )

                if st.session_state.ai_executive_summary is not None:
                    with st.container(border=True):
                        st.markdown(st.session_state.ai_executive_summary)

                # ====================================================
                # DATASET HEALTH
                # ====================================================

                st.write("### 🩺 Dataset Health")

                st.caption(
                    "Overall assessment based on missing data, "
                    "duplicates, and potential outliers."
                )

                with st.container(border=True):
                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric("Health Score", f"{dataset_health['score']}/100")

                    with col2:
                        st.metric("Overall Status", dataset_health["status"])

                    st.progress(max(0, min(dataset_health["score"] / 100, 1)))

                    health_score_value = dataset_health["score"]

                    if health_score_value >= 90:
                        health_explanation = (
                            "The dataset is in excellent condition "
                            "with minimal data-quality issues. "
                            "It is generally suitable for further "
                            "analysis."
                        )

                    elif health_score_value >= 75:
                        health_explanation = (
                            "The dataset is in good condition, "
                            "although some minor data-quality issues "
                            "may require attention before advanced "
                            "analysis."
                        )

                    elif health_score_value >= 50:
                        health_explanation = (
                            "The dataset needs attention. One or more "
                            "data-quality issues such as missing values, "
                            "duplicates, or potential outliers should "
                            "be reviewed before advanced analysis."
                        )

                    else:
                        health_explanation = (
                            "The dataset has significant data-quality "
                            "issues. Missing data, duplicates, or "
                            "potential outliers should be investigated "
                            "and handled before further analysis."
                        )

                    st.markdown("#### 📝 Health Assessment")

                    st.info(health_explanation)

                    # =================================================
                    with st.expander("Score Breakdown", expanded=False):
                        breakdown_col1, breakdown_col2, breakdown_col3 = st.columns(3)

                        with breakdown_col1:
                            st.metric(
                                "Missing Data Impact",
                                f"-{dataset_health['missing_penalty']}"
                            )

                        with breakdown_col2:
                            st.metric(
                                "Duplicate Impact",
                                f"-{dataset_health['duplicate_penalty']}"
                            )

                        with breakdown_col3:
                            st.metric(
                                "Outlier Impact",
                                f"-{dataset_health['outlier_penalty']}"
                            )

                # HEALTH RECOMMENDATIONS

                st.write("### Recommended Actions")

                recommendations = dataset_health["recommendations"]

                with st.container(border=True):
                    if recommendations:
                        for recommendation in recommendations:
                            st.markdown(f"- {recommendation}")
                    else:
                        st.success("No additional actions recommended.")

            # DATASET FILTERS
            # ========================================================

            st.write("### Dataset Filters")
            st.caption("Filter records using the values in any dataset column.")

            filter_columns = df.columns.tolist()

            if filter_columns:
                filter_col1, filter_col2 = st.columns(2)

                with filter_col1:
                    selected_filter_column = st.selectbox(
                        "Select Column",
                        filter_columns,
                        key="filter_column",
                    )

                with filter_col2:
                    selected_values = st.multiselect(
                        "Select Values",
                        df[selected_filter_column].dropna().unique(),
                        key="filter_values",
                    )

                if selected_values:
                    filtered_df = filter_dataframe(
                        df, selected_filter_column, selected_values
                    )

                    st.success(f"{len(filtered_df)} records found.")
                    st.dataframe(filtered_df.head())

        # ============================================================
        # TAB 2 - CLEANING
        # ============================================================

    with tab2:
        st.write("### 🧹 Data Cleaning")

        st.caption("Clean the uploaded dataset and download the processed version.")

        # ========================================================
        col1, col2 = st.columns(2)

        with col1:
            # REMOVE DUPLICATES
            # ========================================================

            if st.button("🗑️ Remove Duplicates", key="remove_duplicates_button"):
                before_rows = len(df)

                try:
                    cleaned_df = remove_duplicates(df.copy())

                    if cleaned_df is None:
                        st.error("The duplicate-removal function returned no dataset.")

                    else:
                        st.session_state.working_df = cleaned_df.copy()

                        st.session_state.automatic_insights = None

                        st.session_state.ai_executive_summary = None

                        st.session_state.rag_fingerprint = None

                        st.session_state.rag_chunks = []

                        st.session_state.rag_embeddings = None

                        removed = before_rows - len(cleaned_df)

                        st.success(
                            f"✅ Duplicates removed successfully. "
                            f"{removed} duplicate record(s) removed."
                        )

                        st.rerun()

                except Exception as e:  # noqa: BLE001 - display duplicate removal failures
                    st.error("Duplicate removal failed.")

                    st.exception(e)

            # ========================================================

        with col2:
            # FILL MISSING VALUES
            # ========================================================

            if st.button("🧩 Fill Missing Values", key="fill_missing_values_button"):
                before_missing = int(df.isnull().sum().sum())

                try:
                    cleaned_df = fill_missing_values(df.copy())

                    if cleaned_df is None:
                        st.error("The missing-value function returned no dataset.")

                    else:
                        st.session_state.working_df = cleaned_df.copy()

                        st.session_state.automatic_insights = None

                        st.session_state.ai_executive_summary = None

                        st.session_state.rag_fingerprint = None

                        st.session_state.rag_chunks = []

                        st.session_state.rag_embeddings = None

                        after_missing = int(cleaned_df.isnull().sum().sum())

                        filled = before_missing - after_missing

                        st.success(
                            f"✅ Missing values processed successfully. "
                            f"{filled} missing value(s) handled."
                        )

                        st.rerun()

                except Exception as e:  # noqa: BLE001 - display preprocessing failures
                    st.error("Missing-value processing failed.")

                    st.exception(e)

            # ========================================================
        # PROCESSED DATASET
        # ========================================================

        st.write("### 📋 Processed Dataset")

        with st.expander("Preview Processed Dataset", expanded=False):
            st.dataframe(df.head(20))

        # ========================================================
        # DOWNLOAD
        # ========================================================

        csv = df.to_csv(index=False)

        st.download_button(
            label="📥 Download Processed Dataset",
            data=csv,
            file_name="processed_dataset.csv",
            mime="text/csv",
            key="download_processed_dataset",
        )

        # ========================================================
        # PDF REPORT
        # ========================================================

        st.write("### 📄 Analytics Report")

        st.caption(
            "Generate a comprehensive PDF report containing "
            "dataset analysis, data quality, automatic insights, "
            "dataset health, recommendations, and AI summary."
        )

        if st.button("📄 Generate Complete PDF Report", key="generate_pdf_report"):
            try:
                with st.spinner("Preparing complete analytics report..."):
                    report_df = df.copy()

                    report_automatic_insights = st.session_state.get(
                        "automatic_insights", None
                    )

                    if report_automatic_insights is None:
                        report_outliers = detect_outliers(report_df)

                        report_summary = dataset_summary(report_df)

                        report_automatic_insights = generate_automatic_insights(
                            report_df,
                            summary=report_summary,
                            outlier_results=report_outliers,
                        )

                        st.session_state.automatic_insights = report_automatic_insights

                    report_dataset_health = calculate_dataset_health(
                        report_automatic_insights
                    )

                    report_ai_summary = st.session_state.get(
                        "ai_executive_summary", None
                    )

                    report_path = generate_report(
                        report_df,
                        automatic_insights=(report_automatic_insights),
                        dataset_health=(report_dataset_health),
                        ai_executive_summary=(report_ai_summary),
                    )

                st.success("✅ Complete PDF report generated successfully!")

                with open(report_path, "rb") as file:
                    pdf_bytes = file.read()

                st.download_button(
                    label="⬇️ Download InsightGPT Report",
                    data=pdf_bytes,
                    file_name="InsightGPT_Report.pdf",
                    mime="application/pdf",
                    key="download_pdf_report",
                )

            except Exception as e:  # noqa: BLE001
                st.error("❌ PDF report generation failed.")

                st.exception(e)

    # ============================================================
    # TAB 3 - VISUALIZATIONS
    # ============================================================

    with tab3:
        st.write("### 📈 Data Visualization")

        numeric_columns = df.select_dtypes(include=["number"]).columns

        # ========================================================
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            # HISTOGRAM
            # ========================================================

            if len(numeric_columns) > 0:
                selected_column = st.selectbox(
                    "Select column for histogram", numeric_columns, key="histogram_column"
                )

                hist_fig = create_histogram(df, selected_column)

                st.plotly_chart(hist_fig, use_container_width=True)

            else:
                st.info("No numerical columns available for histogram.")

            # ========================================================

        with chart_col2:
            # SCATTER
            # ========================================================

            if len(numeric_columns) >= 2:
                x_col = st.selectbox("X-axis", numeric_columns, key="x_axis")

                y_col = st.selectbox("Y-axis", numeric_columns, index=1, key="y_axis")

                scatter_fig = create_scatter(df, x_col, y_col)

                st.plotly_chart(scatter_fig, use_container_width=True)

            # ========================================================
        # ADVANCED ANALYTICS
        # ========================================================

        st.write("## 📊 Advanced Dataset Analytics")

        # ========================================================
        with st.expander("Statistical Summary", expanded=False):
            # STATISTICAL SUMMARY
            # ========================================================

            st.write("### 📋 Statistical Summary")

            statistical_summary = get_statistical_summary(df)

            if statistical_summary is not None:
                st.dataframe(statistical_summary)

            else:
                st.info("No numerical columns available for statistical analysis.")

            # ========================================================
        with st.expander("Numerical Column Insights", expanded=False):
            # COLUMN INSIGHTS
            # ========================================================

            st.write("### 🔢 Numerical Column Insights")

            column_insights = get_column_insights(df)

            if column_insights:
                st.dataframe(column_insights, hide_index=True)

            else:
                st.info("No numerical columns available.")

            # ========================================================
        # CORRELATION
        # ========================================================

        st.write("### 🔗 Correlation Analysis")

        correlation_matrix_result = get_correlation_matrix(df)

        if correlation_matrix_result is not None:
            st.dataframe(correlation_matrix_result.round(3))

            st.write("#### 🔥 Strong Relationships")

            strong_correlations = get_strong_correlations(df)

            if strong_correlations:
                st.dataframe(strong_correlations, hide_index=True)

            else:
                st.info("No strong correlations were detected.")

        else:
            st.info(
                "At least two numerical columns are required for correlation analysis."
            )

        # ========================================================
        # CORRELATION HEATMAP
        # ========================================================

        st.write("### 🌡️ Correlation Heatmap")

        if correlation_matrix_result is not None:
            heatmap_fig = px.imshow(
                correlation_matrix_result,
                text_auto=".2f",
                aspect="auto",
                title="Numerical Feature Correlation",
            )

            heatmap_fig.update_layout(height=600)

            st.plotly_chart(heatmap_fig, use_container_width=True)

        else:
            st.info(
                "At least two numerical columns "
                "are required to generate a correlation heatmap."
            )

        # ========================================================
        with st.expander("Distribution Analysis", expanded=False):
            # DISTRIBUTION
            # ========================================================

            st.write("### 📊 Distribution Analysis")

            if len(numeric_columns) > 0:
                distribution_column = st.selectbox(
                    "Select a numerical column", numeric_columns, key="distribution_column"
                )

                distribution_fig = px.histogram(
                    df,
                    x=distribution_column,
                    marginal="box",
                    title=f"Distribution of {distribution_column}",
                    nbins=30,
                )

                distribution_fig.update_layout(height=500)

                st.plotly_chart(distribution_fig, use_container_width=True)

            else:
                st.info("No numerical columns available for distribution analysis.")

            # ========================================================
        # KEY FINDINGS
        # ========================================================

        st.write("## 🧠 Key Findings")

        analytical_insights = generate_analytical_insights(df)

        if analytical_insights:
            top_insights = analytical_insights[:3]

            finding_columns = st.columns(len(top_insights))

            for i, insight in enumerate(top_insights):
                with finding_columns[i]:
                    st.info(f"📌 {insight}")

            if len(analytical_insights) > 3:
                st.write("### 📋 Additional Findings")

                with st.expander("View all analytical findings"):
                    for i, insight in enumerate(analytical_insights[3:], start=4):
                        st.markdown(f"**{i}.** {insight}")

        else:
            st.info("No automatic analytical insights could be generated.")

        # ========================================================
        # BOX PLOT
        # ========================================================

        st.write("## 📦 Box Plot")

        if len(numeric_columns) > 0:
            box_column = st.selectbox(
                "Select column for Box Plot", numeric_columns, key="box_plot_column"
            )

            box_fig = create_box_plot(df, box_column)

            st.plotly_chart(box_fig, use_container_width=True)

        # ========================================================
        # CATEGORICAL COLUMNS
        # ========================================================

        categorical_columns = df.select_dtypes(include=["object", "category"]).columns

        # ========================================================
        # BAR CHART
        # ========================================================

        st.write("## 📊 Bar Chart")

        if len(categorical_columns) > 0:
            bar_column = st.selectbox(
                "Select categorical column", categorical_columns, key="bar_chart_column"
            )

            bar_fig = create_bar_chart(df, bar_column)

            st.plotly_chart(bar_fig, use_container_width=True)

        else:
            st.info("No categorical columns available for Bar Chart.")

        # ========================================================
        # PIE CHART
        # ========================================================

        st.write("## 🥧 Pie Chart")

        if len(categorical_columns) > 0:
            pie_column = st.selectbox(
                "Select categorical column", categorical_columns, key="pie_chart_column"
            )

            pie_fig = create_pie_chart(df, pie_column)

            st.plotly_chart(pie_fig, use_container_width=True)

        else:
            st.info("No categorical columns available for Pie Chart.")

        # ========================================================
        # LINE CHART
        # ========================================================

        st.write("## 📈 Line Chart")

        if len(numeric_columns) >= 2:
            line_x = st.selectbox(
                "Select X-axis for Line Chart", numeric_columns, key="line_x"
            )

            line_y = st.selectbox(
                "Select Y-axis for Line Chart", numeric_columns, key="line_y"
            )

            line_fig = create_line_chart(df, line_x, line_y)

            st.plotly_chart(line_fig, use_container_width=True)

        else:
            st.info("At least two numerical columns are required for Line Chart.")

    # ============================================================
    # TAB 4 - AI INSIGHTS
    # ============================================================

    with tab4:
        # ========================================================
        # AI CLEANING RECOMMENDATIONS
        # ========================================================

        with st.container(border=True):
            st.write("## AI Cleaning Recommendations")

            st.caption(
                "AI analyzes missing values, duplicates, "
                "data types, and potential outliers."
            )

            if st.button(
                "Generate Cleaning Recommendations", key="cleaning_recommendations"
            ):
                with st.spinner("AI is analyzing data quality..."):
                    cleaning_outliers = detect_outliers(df)

                    cleaning_prompt = generate_cleaning_recommendations(
                        df, summary, cleaning_outliers
                    )

                    cleaning_response = ask_gemini(cleaning_prompt)

                st.write("### AI Recommendations")

                with st.container(border=True):
                    st.markdown(_clean_ai_response(cleaning_response))

        # ========================================================
        # ASK AI
        # ========================================================

        with st.container(border=True):
            st.write("## Ask AI About Your Dataset")

            user_question = st.text_input(
                "Enter your question about the dataset", key="dataset_question"
            )

            if st.button("Generate AI Insight", key="ai_button"):
                if not user_question.strip():
                    st.warning("Please enter a question.")

                else:
                    # =================================================
                    # QUESTION CLASSIFICATION
                    # =================================================

                    question_type = classify_question(user_question)

                    # =================================================
                    # QUESTION INTENT
                    # =================================================

                    question_intent = detect_question_intent(user_question, df)

                    # =================================================
                    # EXISTING GROUPWISE DETECTOR
                    # =================================================

                    try:
                        groupwise_info = detect_groupwise_question(user_question, df)

                    except Exception:  # noqa: BLE001 - fall back to non-groupwise detection
                        groupwise_info = {
                            "is_groupwise": False,
                            "group_column": None,
                            "value_column": None,
                        }

                    # =================================================
                    # FALLBACK GROUPWISE DETECTOR
                    # =================================================

                    if not groupwise_info.get("is_groupwise", False):
                        fallback_groupwise = _detect_groupwise_question_fallback(
                            user_question, df
                        )

                        if fallback_groupwise["is_groupwise"]:
                            groupwise_info = fallback_groupwise

                    # =================================================
                    # SURVIVAL DETECTION
                    # =================================================

                    try:
                        survival_info = detect_survival_question(user_question, df)

                    except Exception:  # noqa: BLE001
                        survival_info = {"is_survival": False, "group_column": None}
                        survival_info = {"is_survival": False, "group_column": None}

                    # =================================================
                    # FORCE INTENT FOR DETECTED GROUPWISE QUESTION
                    # =================================================

                    if groupwise_info.get("is_groupwise", False):
                        question_intent = "groupwise"

                    # =================================================
                    # FORCE INTENT FOR SURVIVAL QUESTION
                    # =================================================

                    if survival_info.get("is_survival", False):
                        question_intent = "survival"

                    elif survival_info.get("mode") == "passenger_records":
                        question_intent = "general"

                    # =================================================
                    # BUILD RELEVANT STATISTICAL CONTEXT
                    # =================================================

                    statistical_context = _build_relevant_statistical_context(
                        user_question, df, groupwise_info, survival_info, question_intent
                    )


                    # =================================================
                    # QUESTION TYPE DISPLAY
                    # =================================================

                    if question_type == "statistical":
                        st.info("Question Type: Statistical Analysis")

                    elif question_type == "rag":
                        st.info("Question Type: Dataset Context / RAG")

                    else:
                        st.info("Question Type: Statistical + RAG Analysis")

                    st.caption(f"Detected intent: {question_intent}")

                    # =================================================
                    # AI ANALYSIS
                    # =================================================

                    with st.spinner("Analyzing dataset..."):
                        # =============================================
                        # RAG RETRIEVAL
                        # =============================================

                        retrieval_mode = "legacy_fallback"
                        retrieval_total_matches = None

                        try:
                            results = retrieve_dataframe_context(
                                user_question,
                                df,
                                current_working_fingerprint,
                            )

                            retrieved_documents = [results.get("documents", [])]
                            retrieval_mode = results.get("mode", "hybrid")
                            retrieval_total_matches = results.get("total_matches")

                        except Exception:  # noqa: BLE001
                            try:
                                results = search_chunks(
                                    user_question, current_working_fingerprint
                                )
                                retrieved_documents = [
                                    results.get("documents", [[]])[0]
                                ]
                            except Exception:  # noqa: BLE001
                                retrieved_documents = [[]]

                        if retrieved_documents and retrieved_documents[0]:
                            retrieved_chunks = "\n\n".join(
                                retrieved_documents[0]
                            )
                        else:
                            retrieved_chunks = "No relevant RAG context found."

                        if retrieval_total_matches is not None:
                            retrieved_chunks = (
                                f"Exact matching records in the dataset: "
                                f"{retrieval_total_matches}.\n"
                                "The retrieved records below are examples "
                                "from these matches.\n\n"
                                + retrieved_chunks
                            )

                        # =============================================
                        # DATASET CONTEXT
                        # =============================================

                        try:
                            dataset_context = generate_dataset_context(df)

                        except Exception:  # noqa: BLE001 - continue without dataset context
                            dataset_context = "Dataset context unavailable."

                        # =============================================
                        # LIMIT RAG CONTEXT
                        # =============================================

                        # RAG is supporting context only.
                        # It must never override computed statistics.

                        if len(retrieved_chunks) > 6000:
                            retrieved_chunks = (
                                retrieved_chunks[:6000]
                                + "\n[Additional RAG context omitted]"
                            )

                        # =============================================
                        # AI PROMPT
                        # =============================================

                        prompt = _build_ai_question_prompt(
                            question=user_question,
                            intent=question_intent,
                            statistical_context=statistical_context,
                            dataset_context=dataset_context,
                            rag_context=retrieved_chunks,
                        )

                        # =============================================
                        # GEMINI RESPONSE
                        # =============================================

                        try:
                            response = ask_gemini(prompt)

                        except Exception as e:  # noqa: BLE001
                            response = f"Unable to generate the AI response.\n\nError: {e}"

                    # =================================================
                    # CLEAN AI RESPONSE
                    # =================================================

                    response = _clean_ai_response(response)

                    # =================================================
                    # RAG RETRIEVAL DISPLAY
                    # =================================================

                    st.write("### RAG Retrieval")

                    retrieved_count = (
                        len(retrieved_documents[0])
                        if (retrieved_documents and len(retrieved_documents) > 0)
                        else 0
                    )

                    if retrieval_total_matches is not None:
                        st.success(
                            f"{retrieved_count} sample records retrieved from "
                            f"{retrieval_total_matches} matching records. "
                            f"Retrieval mode: {retrieval_mode}."
                        )
                    else:
                        st.success(
                            f"{retrieved_count} relevant context records retrieved. "
                            f"Retrieval mode: {retrieval_mode}."
                        )

                    with st.expander("View Retrieved Context"):
                        if retrieved_documents and len(retrieved_documents[0]) > 0:
                            for i, chunk in enumerate(retrieved_documents[0], start=1):
                                st.markdown(f"**Retrieved Context {i}**")

                                st.code(str(chunk)[:1000], language="text")

                        else:
                            st.info("No retrieved context available.")

                    # =================================================
                    # STATISTICAL CONTEXT DISPLAY
                    # =================================================

                    with st.expander("Computed Results & Retrieval Summary"):
                        if statistical_context and statistical_context.strip():
                            st.code(statistical_context, language="text")

                        elif retrieval_total_matches is not None:
                            st.markdown("**Retrieval Summary**")
                            st.write(f"Total matching records: {retrieval_total_matches}")
                            st.write(
                                f"Sample records retrieved: "
                                f"{len(retrieved_documents[0]) if retrieved_documents else 0}"
                            )
                            st.write(f"Retrieval method: {retrieval_mode}")

                        elif retrieved_documents and retrieved_documents[0]:
                            st.markdown("**Retrieval Summary**")
                            st.write(
                                f"Relevant records retrieved: "
                                f"{len(retrieved_documents[0])}"
                            )
                            st.write(f"Retrieval method: {retrieval_mode}")

                        else:
                            st.info("No computed results or retrieved records are available.")

                    # =================================================
                    # AI RESPONSE
                    # =================================================

                    st.write("### AI Analysis")

                    st.caption(
                        "🧠 Generated using intelligent question "
                        "routing, statistical analysis, ChromaDB "
                        "and Gemini."
                    )

                    with st.container(border=True):
                        if response:
                            st.markdown(response)

                        else:
                            st.warning("No AI response was generated.")


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")


st.markdown("""
### 🚀 InsightGPT Lite

AI-Powered Data Analytics and Retrieval-Augmented Query Platform

Developed by Lakshay Kundariya
Internship Project – BCA Data Science
""")
