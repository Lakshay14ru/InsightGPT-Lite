 <div align="center">

# ✨ InsightGPT Lite

### AI-Powered Data Analytics & Retrieval-Augmented Query Platform

**Transform raw datasets into meaningful insights using Python, Machine Learning, and Generative AI.**

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini_AI-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Database-00A67E?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-99_Passed-success?style=for-the-badge)

**Explore • Analyze • Visualize • Ask AI**

</div>

---

## 📌 Overview

**InsightGPT Lite** is an AI-powered data analytics platform that combines traditional data analysis with Generative AI and Retrieval-Augmented Generation (RAG).

Built using Python and Streamlit, it allows users to upload CSV datasets, explore statistical information, clean data, generate interactive visualizations, and ask questions about their datasets using natural language.

The platform integrates statistical analysis, semantic retrieval, vector databases, and Google's Gemini AI to provide context-aware responses and meaningful insights.

## ✨ Key Features

<table>
<tr>
<td width="50%">

### 📊 Data Analytics
- Dataset overview and summaries
- Descriptive statistics
- Correlation analysis
- Advanced statistical analysis
- Automatic insights

</td>
<td width="50%">

### 🧹 Data Cleaning
- Missing-value detection
- Duplicate identification
- Data filtering
- Data preprocessing
- Data quality assessment

</td>
</tr>
<tr>
<td width="50%">

### 📈 Data Visualization
- Interactive charts
- Histograms and bar charts
- Scatter and line plots
- Box and pie charts
- Correlation heatmaps

</td>
<td width="50%">

### 🤖 AI-Powered Insights
- Natural-language questions
- Gemini-powered responses
- AI-assisted data exploration
- Context-aware answers
- Analytical insights

</td>
</tr>
<tr>
<td width="50%">

### 🔎 Hybrid RAG System
- Text chunking
- Semantic embeddings
- ChromaDB vector storage
- Context-based retrieval
- Dataset-aware question answering

</td>
<td width="50%">

### 📄 PDF Reports
- Analytical report generation
- PDF export
- Downloadable reports

</td>
</tr>
</table>

## 🖥️ Application Screenshots

### 📊 Dashboard

Explore dataset information, statistics, and analytical summaries.

![Dashboard](screenshots/dashboard.PNG)

### 🧹 Data Cleaning

Inspect data quality and perform data-cleaning operations.

![Data Cleaning](screenshots/cleaning.PNG)

### 📈 Visualizations

Understand patterns and relationships through interactive charts.

![Visualizations](screenshots/visualisation.PNG)

### 🤖 AI Insights

Ask questions and explore your dataset using AI-powered responses.

![AI Insights](screenshots/ai%20insight.PNG)

## ⚙️ System Architecture

InsightGPT Lite combines statistical analysis and hybrid retrieval to process different types of user questions.

```mermaid
flowchart TD
    A["CSV Dataset Upload"] --> B["Data Processing"]
    B --> C["Data Cleaning"]
    C --> D["Statistical Analysis"]
    D --> E["Visualizations & Insights"]
    E --> F["Natural Language Questions"]
    F --> G["Question Classification"]
    G --> H["Statistical Analysis"]
    G --> I["Hybrid RAG Retrieval"]
    I --> J["Embeddings & ChromaDB"]
    H --> K["Gemini AI"]
    J --> K
    K --> L["Context-Aware Response"]
    L --> M["PDF Report"]
```

## 🧠 AI & Hybrid RAG Technology

The application uses a hybrid approach to answer questions about uploaded datasets.

| Component | Technology | Purpose |
|---|---|---|
| Generative AI | Gemini 2.5 Flash | AI-powered responses |
| Embeddings | Sentence Transformers | Semantic text representation |
| Vector Database | ChromaDB | Vector storage and retrieval |
| Retrieval | Hybrid RAG | Relevant context retrieval |
| Question Handling | Question Classification | Identifies question intent |
| Statistical Analysis | Pandas and NumPy | Data-based calculations |

**How it works:**

1. The uploaded dataset is processed.
2. Relevant information is prepared for retrieval.
3. Sentence Transformers generate embeddings.
4. ChromaDB stores and retrieves relevant information.
5. Statistical calculations provide numerical context.
6. Gemini generates responses using the available context.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Application Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Plotly |
| Generative AI | Google Gemini |
| Embedding Model | Sentence Transformers |
| Vector Database | ChromaDB |
| PDF Generation | FPDF |
| Testing | Python Unittest |

## 📂 Project Structure

```text
InsightGPT-Lite/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
├── pages/
├── reports/
├── screenshots/
├── uploads/
│
├── tests/
│   ├── test_advanced_analytics.py
│   ├── test_data_quality.py
│   ├── test_hybrid_rag.py
│   ├── test_question_classifier.py
│   ├── test_question_detection.py
│   └── test_statistical_analysis.py
│
└── utils/
    ├── advanced_analytics.py
    ├── ai_analytics.py
    ├── ai_cleaning.py
    ├── ai_context.py
    ├── ai_engine.py
    ├── analytics.py
    ├── automatic_insights.py
    ├── chroma_db.py
    ├── data_quality.py
    ├── embedding_model.py
    ├── filtering.py
    ├── hybrid_rag.py
    ├── preprocessing.py
    ├── question_classifier.py
    ├── question_intent.py
    ├── rag_documents.py
    ├── rag_pipeline.py
    ├── rag_retrieval.py
    ├── report_generator.py
    ├── statistical_analysis.py
    ├── statistical_question.py
    └── visualization.py
```

## 🚀 Installation & Setup

Follow these steps to run InsightGPT Lite locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Lakshay14ru/InsightGPT-Lite.git
cd InsightGPT-Lite
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API

Create a `.env` file in the project root directory.

Add your Gemini API key:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Get an API key from [Google AI Studio](https://aistudio.google.com/).

**Security:** Never upload your `.env` file or API key to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 🧪 Testing & Reliability

The project includes automated unit tests covering:

- Advanced analytics
- Data quality assessment
- Hybrid RAG functionality
- Question classification
- Question detection
- Statistical analysis

### Run Tests

```bash
python -m unittest discover -s tests -v
```

<div align="center">

### ✅ 99 Tests Passed

**Full regression test suite successfully completed.**

</div>

## 🎯 Project Objectives

InsightGPT Lite demonstrates the practical integration of data science and Generative AI.

The main objectives are:

- Simplify dataset exploration and analysis.
- Automate important data-quality checks.
- Generate meaningful statistical insights.
- Provide interactive data visualizations.
- Enable natural-language interaction with datasets.
- Apply Retrieval-Augmented Generation to data analytics.

## 🔮 Future Scope

Potential areas for further development include:

- Support for additional data formats.
- More advanced machine learning integration.
- Expanded analytical capabilities.
- Additional visualization options.
- Improved AI-powered data exploration.

---

<div align="center">

## 👨‍💻 Developed By

### Lakshay Kundariya

**BCA – Data Science**

Interested in Data Analytics, Python, Machine Learning, and AI-powered applications.

<br>

[![GitHub](https://img.shields.io/badge/GitHub-Lakshay14ru-181717?style=for-the-badge&logo=github)](https://github.com/Lakshay14ru)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/lakshay-kundariya/)

<br>

**InsightGPT Lite — Making Data Exploration Smarter.**

</div>