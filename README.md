Analyst AI

A Streamlit-based data analysis workspace for CSV and Excel files.

Features
- Upload one dataset for independent analysis, or two related datasets and combine them using a shared key.
- Overview: automatically generated professional dashboard with data-derived KPIs, dashboard-wide date/category filters, multiple automatically selected charts, numeric evidence-backed findings, and optional add/remove custom visuals; dataset profile and preview.
- Automatic Analysis: descriptive analysis, distributions, comparisons and correlations.
- Custom Analysis: choose metrics, calculations, groupings and chart types.
Clean Data: inspect data-quality issues and apply selected cleaning steps to a working copy.
Ask Your Data: local common-question mode without an API key; optional OpenAI-assisted SQL mode.
Download: export the working dataset as CSV or Excel.

 🚀 Live Demo

Try Analyst AI here: [**Open Analyst AI**](https://analyst-ai-57qnnx6nmpzfv7iraztam7.streamlit.app/)
or
Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard generator works without an OpenAI API key. The optional AI question mode requires a key and may incur API costs.


 🔄 How Analyst AI Works

The following flowchart illustrates the application's workflow, from dataset upload to data analysis and AI-powered insights.

```mermaid
flowchart TD
    A([User opens Aalyst AI]) --> B[Upload CSV / Excel File]
    B --> C[Data Loading]
    C --> D[Dataset Profiling]
    D --> E{Choose an Operation}

    E --> F[Data Cleaning]
    E --> G[Exploratory Data Analysis]
    E --> H[Data Visualization]
    E --> I[Ask Your Data]
    E --> J[AI-Powered Insights]

    F --> K[Cleaned Dataset]
    G --> L[Statistical Analysis]
    H --> M[Interactive Plotly Charts]
    I --> N[DuckDB SQL Queries]
    J --> O[AI-Generated Insights]

    K --> P[Results & Insights]
    L --> P
    M --> P
    N --> P
    O --> P

    P --> Q([User Explores Results])
```


Notes
- Dashboard metrics, charts and insights are recalculated from the uploaded/working dataset and shared filters; no demo values are inserted.
- The first dashboard is generated automatically. Custom visual creation is optional; users can add or remove their own charts without building the initial dashboard from scratch.
- Suggested measures and identifiers are inferred from column names and data shape. Review the selected fields before interpreting results.
- The app is a descriptive analysis aid, not a substitute for validating business definitions or causal conclusions.
