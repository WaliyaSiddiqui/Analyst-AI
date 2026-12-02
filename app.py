"""Analyst AI - a beginner-readable data analysis workspace.

The app is organised in this order:
1. Import tools and set up the page.
2. Define small helper functions.
3. Upload and read the user's file.
4. Show the six parts of the workspace.

Pandas does the data work. Streamlit displays the app. Plotly draws the charts.
"""

import hashlib
import io
import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# 1. PAGE SETUP AND APPEARANCE

st.set_page_config(
    page_title="Analyst AI",
    page_icon="📊",
    layout="wide",
)

# 1. PAGE DESIGN

st.markdown("""
<style>

.stApp {
    background-color: #0b0c12;
    color: white;
}

.block-container {
    padding-top: 2rem;
    max-width: 1450px;
}

[data-testid="stSidebar"] {
    background-color: #131520;
}

h1, h2, h3 {
    color: white;
}

.aa-hero {
    background: linear-gradient(120deg, #292044, #141622);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #393052;
    margin-bottom: 25px;
}

.aa-kicker {
    color: #b8adff;
    font-size: 13px;
}

.aa-title {
    color: white;
    font-size: 42px;
    font-weight: bold;
    margin: 10px 0;
}

.aa-subtitle {
    color: #c2c0d2;
    font-size: 16px;
}

.aa-pill {
    display: inline-block;
    background: #30284c;
    color: #d6d0ff;
    padding: 7px 12px;
    border-radius: 20px;
    margin-top: 15px;
}

[data-testid="stMetric"] {
    background-color: #191c29;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #393052;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(120deg, #7865dc, #6656b9);
    color: white;
    border-radius: 10px;
    border: 1px solid #8b7be0;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(120deg, #8978eb, #7565ca);
    border-color: #c5bbff;
    transform: translateY(-1px);
}

.stTabs [aria-selected="true"] {
    color: #b8adff;
}

</style>
""", unsafe_allow_html=True)

# 2. MAIN HEADING

st.html("""
<section class="aa-hero">

    <div class="aa-kicker">
        YOUR PERSONAL ANALYTICS WORKSPACE
    </div>

    <div class="aa-title">
        Analyst AI<span style="color:#a99aff">.</span>
    </div>

    <div class="aa-subtitle">
        Go beyond charts. Discover patterns, investigate the numbers,
        clean your data, and ask better questions.
    </div>

    <span class="aa-pill">
        ✦ Analyse · Explain · Explore
    </span>

</section>
""")

# 2. DATA-RELATED HELPER FUNCTIONS

def read_uploaded_file(file_bytes, file_name):
    """Read an uploaded CSV or Excel file and return it as a DataFrame."""
    file_data = io.BytesIO(file_bytes)

    if file_name.lower().endswith(".csv"):
        try:
            return pd.read_csv(file_data)
        except UnicodeDecodeError:
            # Some CSV files use a different text encoding.
            file_data.seek(0)
            return pd.read_csv(file_data, encoding="latin-1")

    return pd.read_excel(file_data)

def make_column_profile(data):
    """Create a summary of each column's type, missing values and unique values."""
    profile_rows = []

    for column in data.columns:
        missing_count = int(data[column].isna().sum())
        missing_percent = data[column].isna().mean() * 100
        unique_count = int(data[column].nunique(dropna=True))

        profile_rows.append(
            {
                "Column": str(column),
                "Data type": str(data[column].dtype),
                "Missing": missing_count,
                "Missing %": round(missing_percent, 2),
                "Unique values": unique_count,
            }
        )

    return pd.DataFrame(profile_rows)


def find_cleaning_issues(data):
    """Find basic cleaning issues without changing the original data."""
    issue_rows = []

    for column in data.columns:
        missing_count = int(data[column].isna().sum())

        if missing_count > 0:
            issue_rows.append(
                {
                    "Column": str(column),
                    "Finding": f"{missing_count:,} missing values",
                    "Suggested action": "Investigate why values are missing before filling them",
                }
            )

        # Text columns can contain accidental spaces at the beginning or end.
        if data[column].dtype == "object":
            text_values = data[column].dropna().astype(str)
            extra_spaces = int(text_values.str.strip().ne(text_values).sum())

            if extra_spaces > 0:
                issue_rows.append(
                    {
                        "Column": str(column),
                        "Finding": f"{extra_spaces:,} values contain extra spaces",
                        "Suggested action": "Trim leading and trailing spaces",
                    }
                )

    duplicate_count = int(data.duplicated().sum())

    if duplicate_count > 0:
        issue_rows.append(
            {
                "Column": "Entire row",
                "Finding": f"{duplicate_count:,} exact duplicate rows",
                "Suggested action": "Review these rows before removing them",
            }
        )

    return pd.DataFrame(
        issue_rows,
        columns=["Column", "Finding", "Suggested action"],
    )


def clean_data(data, options):
    """Apply only the cleaning choices selected by the user."""
    cleaned_data = data.copy()
    changes = []

    # Standardise text values.
    text_columns = cleaned_data.select_dtypes(include=["object", "string"]).columns
    if options.get("trim_spaces"):
        for column in text_columns:
            cleaned_data[column] = cleaned_data[column].map(
                lambda value: value.strip() if isinstance(value, str) else value
            )
        changes.append("Trimmed extra spaces")

    text_case = options.get("text_case", "Keep original")
    if text_case != "Keep original":
        for column in text_columns:
            values = cleaned_data[column]
            if text_case == "lowercase":
                cleaned_data[column] = values.map(lambda value: value.lower() if isinstance(value, str) else value)
            elif text_case == "UPPERCASE":
                cleaned_data[column] = values.map(lambda value: value.upper() if isinstance(value, str) else value)
            elif text_case == "Title Case":
                cleaned_data[column] = values.map(lambda value: value.title() if isinstance(value, str) else value)
        changes.append(f"Changed text to {text_case}")

    # Handle missing values column by column.
    for column, method in options.get("missing_actions", {}).items():
        if method == "Remove rows":
            cleaned_data = cleaned_data.dropna(subset=[column])
            changes.append(f"Removed rows missing {column}")
        elif method == "Fill with mean" and pd.api.types.is_numeric_dtype(cleaned_data[column]):
            if cleaned_data[column].notna().any():
                cleaned_data[column] = cleaned_data[column].fillna(cleaned_data[column].mean())
                changes.append(f"Filled {column} missing values with mean")
        elif method == "Fill with median" and pd.api.types.is_numeric_dtype(cleaned_data[column]):
            if cleaned_data[column].notna().any():
                cleaned_data[column] = cleaned_data[column].fillna(cleaned_data[column].median())
                changes.append(f"Filled {column} missing values with median")
        elif method == "Fill with mode":
            modes = cleaned_data[column].mode(dropna=True)
            if not modes.empty:
                cleaned_data[column] = cleaned_data[column].fillna(modes.iloc[0])
                changes.append(f"Filled {column} missing values with mode")
        elif method == "Fill with custom value":
            custom_value = options.get("custom_missing_values", {}).get(column, "")
            cleaned_data[column] = cleaned_data[column].fillna(custom_value)
            changes.append(f"Filled {column} missing values with a custom value")

    # Remove exact duplicate rows only when requested.
    if options.get("remove_duplicates"):
        before = len(cleaned_data)
        cleaned_data = cleaned_data.drop_duplicates()
        changes.append(f"Removed {before - len(cleaned_data):,} duplicate rows")

    # Convert selected columns to dates or numeric values.
    for column in options.get("date_columns", []):
        cleaned_data[column] = pd.to_datetime(cleaned_data[column], errors="coerce")
        changes.append(f"Converted {column} to date format (unreadable values become missing)")
    for column in options.get("number_columns", []):
        cleaned_data[column] = pd.to_numeric(cleaned_data[column], errors="coerce")
        changes.append(f"Converted {column} to numeric format (unreadable values become missing)")

    # Remove columns only when the user explicitly selects them.
    remove_columns = options.get("remove_columns", [])
    if remove_columns:
        cleaned_data = cleaned_data.drop(columns=remove_columns)
        changes.append("Removed columns: " + ", ".join(remove_columns))

    return cleaned_data, changes


def get_numeric_columns(data):
    """Return columns containing numbers."""
    return data.select_dtypes(include=np.number).columns.tolist()


def get_category_columns(data, maximum_categories=30):
    """Return text/category columns with a manageable number of groups."""
    category_columns = []

    for column in data.columns:
        is_category = (
            pd.api.types.is_object_dtype(data[column])
            or pd.api.types.is_string_dtype(data[column])
            or pd.api.types.is_bool_dtype(data[column])
            or isinstance(data[column].dtype, pd.CategoricalDtype)
        )

        if is_category:
            unique_count = data[column].nunique(dropna=True)

            if 2 <= unique_count <= maximum_categories:
                category_columns.append(column)

    return category_columns


def find_likely_amount_column(columns):
    """Suggest a numeric column that may represent money or transaction value."""
    possible_names = (
        "amount", "amt", "revenue", "sales", "spend", "spent", "purchase",
        "payment", "price", "value", "bill", "transaction", "trans_amt", "txn",
    )

    for column in columns:
        column_name = str(column).lower()

        if any(word in column_name for word in possible_names):
            return column

    return None


def format_number(value):
    """Format a number so it is easier to read on screen."""
    if pd.isna(value):
        return "—"

    if isinstance(value, (int, np.integer)):
        return f"{value:,}"

    if isinstance(value, (float, np.floating)):
        return f"{value:,.2f}"

    return str(value)


def dashboard_column_suggestions(data):
    """Suggest measures, dimensions, IDs and dates without treating IDs as measures."""
    numeric = get_numeric_columns(data)
    id_words = ("id", "_id", "number", "num", "code", "zip", "postal", "account", "phone")
    measures = []
    for column in numeric:
        name = str(column).lower().replace(" ", "_")
        looks_like_id = any(word in name for word in id_words) or name.endswith(("id", "num", "code"))
        mostly_unique = len(data) > 0 and data[column].nunique(dropna=True) / len(data) > 0.9
        looks_like_measure = any(word in name for word in ("amount", "amt", "revenue", "sales", "spend", "spent", "price", "value", "balance", "salary", "cost", "payment"))
        if not looks_like_id and (not mostly_unique or looks_like_measure):
            measures.append(column)

    # Prefer a clearly named business measure, otherwise use the first safe numeric field.
    preferred = find_likely_amount_column(measures)
    if preferred is None and measures:
        preferred = measures[0]

    ids = [c for c in data.columns if any(w in str(c).lower().replace(" ", "_") for w in ("customer_id", "client_num", "user_id", "member_id", "account_id"))]
    if not ids:
        ids = [c for c in data.columns if str(c).lower().endswith(("_id", "id")) and data[c].nunique(dropna=True) > 1]

    categories = get_category_columns(data, maximum_categories=50)
    dates = []
    for column in data.columns:
        series = data[column]
        name_suggests_date = any(w in str(column).lower() for w in ("date", "time", "month", "year"))
        if pd.api.types.is_datetime64_any_dtype(series):
            dates.append(column)
        elif name_suggests_date and (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            parsed = pd.to_datetime(series, errors="coerce")
            if parsed.notna().mean() >= 0.65:
                dates.append(column)
    categories = [column for column in categories if column not in dates]
    return measures, categories, ids, dates, preferred


def _dashboard_plot_style(fig, height=330):
    """Apply Analyst AI's shared dark dashboard styling."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=14, r=14, t=58, b=18),
        height=height,
        legend_title_text="",
        title_font=dict(size=15),
        font=dict(color="#d9d7e8"),
        hoverlabel=dict(bgcolor="#1b1b2a", bordercolor="#7164b5"),
    )
    return fig


def _dashboard_build_chart(data, metric, group, chart_type, aggregation="Sum", date_column=None):
    """Build a chart from the current filtered data and selected fields."""
    frame = data.copy()
    numeric = pd.to_numeric(frame[metric], errors="coerce")
    frame["_aa_value"] = numeric
    agg_map = {"Sum": "sum", "Average": "mean", "Median": "median", "Count": "count", "Minimum": "min", "Maximum": "max"}
    agg = agg_map.get(aggregation, "sum")

    if chart_type == "Distribution":
        fig = px.histogram(frame, x=metric, nbins=30, title=f"Distribution of {metric}")
    elif chart_type == "Box plot":
        if group and group != "(No grouping)":
            fig = px.box(frame, x=group, y=metric, title=f"{metric} distribution by {group}")
        else:
            fig = px.box(frame, y=metric, title=f"Distribution of {metric}")
    elif chart_type == "Relationship":
        numeric_columns = get_numeric_columns(frame)
        candidates = [c for c in numeric_columns if c != metric]
        if not candidates:
            fig = px.histogram(frame, x=metric, nbins=30, title=f"Distribution of {metric}")
        else:
            second = candidates[0]
            fig = px.scatter(frame, x=second, y=metric, opacity=0.65, title=f"Relationship: {metric} vs {second}")
    elif date_column and chart_type == "Trend":
        temp = frame.assign(_aa_date=pd.to_datetime(frame[date_column], errors="coerce"))
        temp = temp.dropna(subset=["_aa_date"])
        if temp.empty:
            fig = px.bar(title="No valid dates in the selected range")
        else:
            temp["_aa_period"] = temp["_aa_date"].dt.to_period("M").dt.to_timestamp()
            trend = temp.groupby("_aa_period", as_index=False)["_aa_value"].agg(agg)
            fig = px.area(trend, x="_aa_period", y="_aa_value", markers=True, title=f"{aggregation} {metric} over time")
            fig.update_traces(line_color="#9b8cff", fillcolor="rgba(155,140,255,.18)")
    elif group and group != "(No grouping)":
        grouped = frame.groupby(group, dropna=False)["_aa_value"].agg(agg).reset_index()
        grouped = grouped.sort_values("_aa_value", ascending=False).head(15)
        if chart_type == "Donut":
            fig = px.pie(grouped, names=group, values="_aa_value", hole=0.62, title=f"{aggregation} {metric} by {group}")
        elif chart_type == "Treemap":
            fig = px.treemap(grouped, path=[group], values="_aa_value", title=f"{aggregation} {metric} by {group}")
        else:
            fig = px.bar(grouped, x=group, y="_aa_value", title=f"Top groups · {aggregation} {metric}", text_auto=".2s")
    else:
        fig = px.histogram(frame, x=metric, nbins=30, title=f"Distribution of {metric}")
    return _dashboard_plot_style(fig)


def _dashboard_insights(data, metric, group, date_column, entity_column):
    """Produce numeric, evidence-backed observations; avoid causal language."""
    insights = []
    values = pd.to_numeric(data[metric], errors="coerce").dropna()
    if values.empty:
        return ["There are no valid numeric values for the selected metric."]

    insights.append(f"**{metric}:** {format_number(values.sum())} total across {len(values):,} non-missing records; average {format_number(values.mean())} and median {format_number(values.median())}.")
    if len(values) >= 5 and values.median() != 0:
        ratio = values.mean() / abs(values.median())
        if ratio > 1.5:
            insights.append(f"The average is {ratio:.1f}× the median. A smaller number of high values may be lifting the average; inspect the distribution and outliers.")
        elif ratio < 0.67:
            insights.append(f"The average is substantially below the median ({ratio:.2f}×). Check for low or negative values and the shape of the distribution.")
        else:
            insights.append("The average and median are relatively close, suggesting the centre of this metric is not dominated by a very large mean–median gap.")

    if group and group != "(No grouping)":
        grouped = data.assign(_aa_metric=pd.to_numeric(data[metric], errors="coerce")).groupby(group, dropna=False)["_aa_metric"].sum(min_count=1).dropna().sort_values(ascending=False)
        if len(grouped):
            total = grouped.sum()
            leader_share = grouped.iloc[0] / total * 100 if total else np.nan
            insights.append(f"**Leading {group}:** {grouped.index[0]} records the highest {metric} ({format_number(grouped.iloc[0])})." + (f" It represents {leader_share:.1f}% of the grouped total." if pd.notna(leader_share) else ""))
            if len(grouped) > 1:
                insights.append(f"The leading group is {grouped.iloc[0] / grouped.iloc[-1]:.1f}× the lowest group by {metric}, when the lowest group's value is non-zero." if grouped.iloc[-1] != 0 else f"The lowest {group} has a zero total for {metric}; review its record count before interpreting the gap.")
            if entity_column:
                entity_counts = data.groupby(group, dropna=False)[entity_column].nunique().sort_values(ascending=False)
                if len(entity_counts) and grouped.index[0] in entity_counts.index:
                    leader_customers = int(entity_counts.loc[grouped.index[0]])
                    insights.append(f"The top-revenue group contains {leader_customers:,} distinct {entity_column} values. Compare this with its average per-entity value before concluding whether volume or spend explains its lead.")

    if date_column:
        temp = data.assign(_aa_date=pd.to_datetime(data[date_column], errors="coerce"), _aa_metric=pd.to_numeric(data[metric], errors="coerce")).dropna(subset=["_aa_date", "_aa_metric"])
        if len(temp) >= 2:
            temp["_aa_period"] = temp["_aa_date"].dt.to_period("M").dt.to_timestamp()
            monthly = temp.groupby("_aa_period")["_aa_metric"].sum().sort_index()
            if len(monthly) >= 2:
                first, last = monthly.iloc[0], monthly.iloc[-1]
                if first != 0:
                    change = (last - first) / abs(first) * 100
                    direction = "increased" if change > 0 else "decreased" if change < 0 else "was unchanged"
                    insights.append(f"**Period comparison:** monthly {metric} {direction} by {abs(change):.1f}% between {monthly.index[0]:%b %Y} and {monthly.index[-1]:%b %Y}. This compares the first and last observed months, not seasonally adjusted performance.")
                else:
                    insights.append("The first observed month has a zero total, so percentage change from that month is not meaningful.")

    numeric_columns = get_numeric_columns(data)
    numeric_columns = [c for c in numeric_columns if c != metric and data[c].nunique(dropna=True) > 2]
    if numeric_columns:
        correlations = data[[metric] + numeric_columns].corr(numeric_only=True)[metric].drop(metric).dropna()
        if not correlations.empty:
            strongest = correlations.loc[correlations.abs().idxmax()]
            insights.append(f"**Strongest numeric association:** {metric} and {correlations.abs().idxmax()} have a correlation of {strongest:.2f}. Correlation does not establish causation.")

    return insights[:6]


def show_professional_dashboard(data):
    """Automatically build a data-aware dashboard, with optional user editing."""
    st.markdown("### Your analytics dashboard")
    st.caption("Analyst AI builds this dashboard automatically. Customisation is optional—use the controls only when you want to change or extend it.")

    if data.empty:
        st.warning("There are no rows to visualise. Check the uploaded or cleaned dataset.")
        return

    measures, categories, ids, dates, preferred = dashboard_column_suggestions(data)
    if not measures:
        st.info("This dataset has no safe numeric measure. Analyst AI can still summarise record counts, categories and data quality.")
        st.metric("Total records", f"{len(data):,}")
        st.metric("Columns", f"{len(data.columns):,}")
        if categories:
            category = categories[0]
            st.dataframe(data[category].value_counts(dropna=False).rename_axis(category).reset_index(name="Records"), use_container_width=True)
        return

    default_metric = preferred if preferred in measures else measures[0]
    filterable_categories = [c for c in categories if 2 <= data[c].nunique(dropna=True) <= 40]
    filtered = data.copy()

    # Dashboard-wide filters: every KPI, chart and insight uses the same filtered frame.
    with st.expander("Filters", expanded=False):
        filter_cols = st.columns(3)
        date_column = None
        if dates:
            date_column = filter_cols[0].selectbox("Date field", dates, key="aa_dash_date_field")
            parsed = pd.to_datetime(filtered[date_column], errors="coerce")
            valid = parsed.dropna()
            if not valid.empty:
                min_date, max_date = valid.min().date(), valid.max().date()
                date_range = filter_cols[1].date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date, key="aa_dash_date_range")
                if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                    filtered = filtered.loc[parsed.dt.date.between(date_range[0], date_range[1])]
        selected_filters = []
        for index, column in enumerate(filterable_categories[:2]):
            values = sorted(filtered[column].dropna().astype(str).unique().tolist())
            if 1 < len(values) <= 40:
                selected = filter_cols[(index + 1) % 3].multiselect(f"{column}", values, default=values, key=f"aa_dash_filter_{index}_{column}")
                selected_filters.append((column, selected))
        for column, selected in selected_filters:
            filtered = filtered[filtered[column].astype(str).isin(selected)]

    if filtered.empty:
        st.warning("No records match the selected filters. Widen the date range or include more categories.")
        return

    # User may choose the principal measure, but a useful dashboard exists immediately.
    top_controls = st.columns([1.25, 1, 1, 1])
    metric = top_controls[0].selectbox("Dashboard metric", measures, index=measures.index(default_metric), key="aa_dash_metric")
    group_options = ["(No grouping)"] + categories
    default_group = categories[0] if categories else "(No grouping)"
    group = top_controls[1].selectbox("Main comparison", group_options, index=group_options.index(default_group), key="aa_dash_group")
    aggregation = top_controls[2].selectbox("Calculation", ["Sum", "Average", "Median", "Count", "Minimum", "Maximum"], key="aa_dash_aggregation")
    main_visual = top_controls[3].selectbox("Main visual", ["Bar", "Donut", "Treemap"], key="aa_dash_main_visual")

    metric_values = pd.to_numeric(filtered[metric], errors="coerce")
    entity_column = ids[0] if ids else None
    total = metric_values.sum(min_count=1)
    average = metric_values.mean()
    distinct_entities = filtered[entity_column].nunique(dropna=True) if entity_column else None
    st.markdown("#### Performance overview")
    kpis = st.columns(4)
    kpis[0].metric("Records", f"{len(filtered):,}")
    kpis[1].metric(f"Unique {entity_column}" if entity_column else "Distinct metric values", f"{distinct_entities:,}" if distinct_entities is not None else f"{metric_values.nunique():,}")
    kpis[2].metric(f"Total · {metric}", format_number(total))
    kpis[3].metric(f"Average · {metric}", format_number(average))

    # Automatically select relevant visuals based on available data.
    st.markdown("#### Automatically generated analysis")
    chart_specs = []
    if date_column:
        chart_specs.append(("Trend", metric, "(No grouping)", "Sum", date_column))
    if group != "(No grouping)":
        chart_specs.append((main_visual, metric, group, aggregation, None))
        if len(filterable_categories) > 1:
            second_group = next((c for c in filterable_categories if c != group), None)
            if second_group:
                chart_specs.append(("Donut", metric, second_group, "Sum", None))
    chart_specs.append(("Distribution", metric, "(No grouping)", "Sum", None))
    if len(get_numeric_columns(filtered)) >= 2:
        chart_specs.append(("Relationship", metric, "(No grouping)", "Sum", None))
    chart_specs = chart_specs[:4]

    for start in range(0, len(chart_specs), 2):
        columns = st.columns(2)
        for offset, spec in enumerate(chart_specs[start:start + 2]):
            chart_type, chart_metric, chart_group, chart_agg, chart_date = spec
            with columns[offset]:
                fig = _dashboard_build_chart(filtered, chart_metric, chart_group, chart_type, chart_agg, chart_date)
                st.plotly_chart(fig, use_container_width=True, key=f"aa_auto_chart_{start}_{offset}")

    st.markdown("#### What the data tells us")
    insights = _dashboard_insights(filtered, metric, group, date_column, entity_column)
    insight_columns = st.columns(2)
    for index, insight in enumerate(insights):
        with insight_columns[index % 2]:
            st.info(insight)

    # Optional chart builder. The default dashboard above is already complete.
    with st.expander("＋ Add or customise dashboard visuals (optional)", expanded=False):
        st.caption("Your automatic dashboard stays in place. Add your own visualisations below whenever you need another view.")
        custom_cols = st.columns(4)
        custom_metric = custom_cols[0].selectbox("Metric", measures, key="aa_custom_metric")
        custom_group_options = ["(No grouping)"] + categories
        custom_group = custom_cols[1].selectbox("Group by", custom_group_options, key="aa_custom_group")
        custom_type = custom_cols[2].selectbox("Visual type", ["Bar", "Donut", "Treemap", "Distribution", "Box plot", "Relationship"] + (["Trend"] if date_column else []), key="aa_custom_type")
        custom_agg = custom_cols[3].selectbox("Calculation", ["Sum", "Average", "Median", "Count", "Minimum", "Maximum"], key="aa_custom_agg")
        if st.button("Add visual to my dashboard", key="aa_add_visual", type="primary"):
            specs = st.session_state.get("aa_custom_dashboard_specs", [])
            specs.append({"metric": custom_metric, "group": custom_group, "type": custom_type, "agg": custom_agg, "date": date_column if custom_type == "Trend" else None})
            st.session_state["aa_custom_dashboard_specs"] = specs
            st.rerun()

        custom_specs = st.session_state.get("aa_custom_dashboard_specs", [])
        if custom_specs:
            st.markdown("**Your added visuals**")
            for index, spec in enumerate(custom_specs):
                chart_cols = st.columns([5, 1])
                with chart_cols[0]:
                    st.plotly_chart(_dashboard_build_chart(filtered, spec["metric"], spec["group"], spec["type"], spec["agg"], spec.get("date")), use_container_width=True, key=f"aa_custom_chart_{index}")
                with chart_cols[1]:
                    st.write("")
                    if st.button("Remove", key=f"aa_remove_visual_{index}"):
                        custom_specs.pop(index)
                        st.session_state["aa_custom_dashboard_specs"] = custom_specs
                        st.rerun()
        else:
            st.caption("No extra visuals added yet.")

    with st.expander("View the data behind this dashboard"):
        st.caption(f"All dashboard components above use the same {len(filtered):,} filtered records.")
        st.dataframe(filtered.head(200), use_container_width=True, hide_index=True)

# 3. AUTOMATIC ANALYSIS

def show_automatic_analysis(data):
    """Run useful descriptive checks and show findings supported by the data."""
    numeric_columns = get_numeric_columns(data)
    category_columns = get_category_columns(data)
    amount_column = find_likely_amount_column(numeric_columns)
    number_of_findings = 0

    st.subheader("Dataset at a glance")

    metric_boxes = st.columns(4)
    metric_boxes[0].metric("Records", f"{len(data):,}")
    metric_boxes[1].metric("Columns", f"{len(data.columns):,}")
    metric_boxes[2].metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
    metric_boxes[3].metric("Missing cells", f"{int(data.isna().sum().sum()):,}")

    st.subheader("What stands out")

    # If a likely amount column exists, show its basic summary.
    if amount_column is not None:
        amount_values = data[amount_column]
        total_amount = amount_values.sum()
        average_amount = amount_values.mean()
        median_amount = amount_values.median()

        st.markdown(
            f"""
            <div class="insight-card">
                <b>{amount_column}: overall summary</b><br>
                Total = <b>{format_number(total_amount)}</b> ·
                Average = <b>{format_number(average_amount)}</b> ·
                Median = <b>{format_number(median_amount)}</b><br>
                <small>These are descriptive totals. Confirm the column's business meaning and units.</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
        number_of_findings += 1

    # Find the numeric column with the largest standard deviation.
    # This describes spread; it does not mean the column is most important.
    if numeric_columns:
        spread_results = []

        for column in numeric_columns:
            values = data[column].dropna()

            if len(values) > 0:
                standard_deviation = values.std() if len(values) > 1 else 0
                spread_results.append((column, standard_deviation))

        if spread_results:
            widest_column, widest_spread = max(
                spread_results,
                key=lambda result: result[1],
            )

            st.markdown(
                f"""
                <div class="insight-card">
                    <b>Largest numeric spread</b><br>
                    <b>{widest_column}</b> has the largest standard deviation
                    ({format_number(widest_spread)}) among numeric columns.<br>
                    <small>Spread is not the same as business importance. Compare columns with similar units.</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
            number_of_findings += 1

    # Compare a numeric measure across a category, when both types are available.
    if category_columns and numeric_columns:
        group_column = next(
            (column for column in category_columns
             if data[column].nunique(dropna=True) <= 15),
            category_columns[0],
        )
        measure_column = amount_column or numeric_columns[0]

        grouped_data = data.groupby(
            group_column,
            dropna=False,
        )[measure_column].agg(["sum", "mean", "count"])

        grouped_data = grouped_data.sort_values("sum", ascending=False)

        if not grouped_data.empty:
            top_group = grouped_data.index[0]
            top_values = grouped_data.iloc[0]

            st.markdown(
                f"""
                <div class="insight-card">
                    <b>{measure_column} by {group_column}</b><br>
                    <b>{top_group}</b> has the highest total
                    ({format_number(top_values['sum'])}). Its average is
                    {format_number(top_values['mean'])} across
                    {int(top_values['count']):,} non-missing records.<br>
                    <small>This is a group comparison, not proof of what caused the difference.</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
            number_of_findings += 1

            st.markdown("##### Group comparison")
            chart_data = grouped_data.head(15).reset_index()

            total_chart = px.bar(
                chart_data,
                x=group_column,
                y="sum",
                title=f"Total {measure_column} by {group_column}",
                labels={"sum": f"Total {measure_column}"},
            )
            st.plotly_chart(total_chart, use_container_width=True)

            count_chart = px.bar(
                chart_data,
                x=group_column,
                y="count",
                title=f"Record count by {group_column}",
                labels={"count": "Record count"},
            )
            st.plotly_chart(count_chart, use_container_width=True)

    # Let the user inspect one numeric column at a time. This keeps the chart readable.
    if numeric_columns:
        st.markdown("##### Understand a numeric distribution")
        distribution_column = st.selectbox(
            "Choose a numeric column",
            numeric_columns,
            key="automatic_distribution_column",
        )
        show_log_scale = st.checkbox(
            "Use a logarithmic x-axis (helpful when a few values are extremely large)",
            value=False,
            key="automatic_distribution_log",
        )

        distribution_values = data[distribution_column].dropna()
        if not distribution_values.empty:
            distribution_chart = px.histogram(
                data,
                x=distribution_column,
                nbins=20,
                title=f"How often each value range appears: {distribution_column}",
                labels={distribution_column: distribution_column, "count": "Number of records"},
            )
            if show_log_scale and (distribution_values > 0).all():
                distribution_chart.update_xaxes(type="log")
            distribution_chart.update_layout(
                xaxis_title=distribution_column,
                yaxis_title="Number of records",
                bargap=0.08,
            )
            st.plotly_chart(distribution_chart, use_container_width=True)
            first_metric, second_metric, third_metric = st.columns(3)
            first_metric.metric("Average", format_number(distribution_values.mean()))
            second_metric.metric("Median", format_number(distribution_values.median()))
            third_metric.metric("Values shown", f"{len(distribution_values):,}")
            st.markdown(
                "**How to read this:** Each bar counts records in a range. "
                "A tall bar means many records fall in that range. A long stretch of short bars "
                "to one side means a few records have unusually high or low values."
            )
            with st.expander("Show a box plot to check spread and outliers"):
                box_chart = px.box(data, x=distribution_column, points="outliers", title=f"Spread of {distribution_column}")
                st.plotly_chart(box_chart, use_container_width=True)
                st.caption("The line inside the box is the median. The box covers the middle 50% of values. Dots beyond the whiskers may be outliers.")
        else:
            st.info("This column has no non-missing values to plot.")

    # Correlation compares how two numeric columns move together.
    if len(numeric_columns) >= 2:
        correlation_table = data[numeric_columns].corr(numeric_only=True)
        correlation_pairs = []

        for first_position, first_column in enumerate(numeric_columns):
            for second_column in numeric_columns[first_position + 1:]:
                correlation_value = correlation_table.loc[
                    first_column,
                    second_column,
                ]

                if pd.notna(correlation_value):
                    correlation_pairs.append(
                        (first_column, second_column, correlation_value)
                    )

        if correlation_pairs:
            first_column, second_column, strongest_value = max(
                correlation_pairs,
                key=lambda pair: abs(pair[2]),
            )

            st.markdown(
                f"""
                <div class="insight-card">
                    <b>Strongest numeric association found</b><br>
                    <b>{first_column}</b> and <b>{second_column}</b> have a
                    correlation of <b>{strongest_value:.2f}</b>.<br>
                    <small>Correlation describes association, not causation. Outliers and other variables can affect it.</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

            number_of_findings += 1

            with st.expander("View full correlation matrix"):
                correlation_chart = px.imshow(
                    correlation_table,
                    text_auto=".2f",
                    aspect="auto",
                    title="Numeric correlation matrix",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                )
                st.plotly_chart(correlation_chart, use_container_width=True)

    if number_of_findings == 0:
        st.info(
            "This dataset has limited numeric or category columns for these checks. "
            "Use the column profile and Custom Analysis to explore it."
        )

    st.caption(
        "Automatic findings are descriptive and data-driven. They do not infer "
        "causation or business meaning from column names alone."
    )


def answer_question_without_api(question, data):
    """Answer common data questions with Pandas, without an external AI service."""
    question_words = question.lower().replace("_", " ")
    numeric_columns = get_numeric_columns(data)

    # Match a column when its name appears in the question.
    mentioned_columns = []
    for column in data.columns:
        readable_name = str(column).lower().replace("_", " ")
        if readable_name in question_words:
            mentioned_columns.append(column)

    numeric_measure = next(
        (column for column in mentioned_columns if column in numeric_columns),
        None,
    )
    if numeric_measure is None:
        numeric_measure = find_likely_amount_column(numeric_columns)

    group_column = next(
        (column for column in mentioned_columns if column not in numeric_columns),
        None,
    )

    wants_lowest = any(word in question_words for word in ["lowest", "least", "smallest", "minimum"])
    wants_average = any(word in question_words for word in ["average", "mean", "avg"] )
    wants_median = "median" in question_words
    wants_count = any(word in question_words for word in ["how many", "number of", "count of", "most customers", "highest number of customers"])

    # Questions about the number of rows do not need a numeric column.
    if group_column is None and any(word in question_words for word in ["how many rows", "how many records", "number of transactions", "total records"]):
        return f"There are **{len(data):,} records** in the current dataset."

    if "missing" in question_words or "null" in question_words:
        missing_total = int(data.isna().sum().sum())
        missing_by_column = data.isna().sum().sort_values(ascending=False)
        missing_by_column = missing_by_column[missing_by_column > 0]
        if missing_by_column.empty:
            return "There are no missing cells in the current dataset."
        return (
            f"There are **{missing_total:,} missing cells** in total.\n\n"
            + missing_by_column.rename("Missing values").to_frame().to_markdown()
        )

    if "duplicate" in question_words:
        return f"The dataset contains **{int(data.duplicated().sum()):,} exact duplicate rows**."

    if group_column is not None and numeric_measure is not None:
        # A customer question means distinct customers, not transaction-row count.
        if "customer" in question_words:
            customer_column = next(
                (column for column in data.columns
                 if ("customer" in str(column).lower() and "id" in str(column).lower())
                 or str(column).lower() in ["client_num", "client_id", "customerid", "cust_id"]),
                None,
            )
            if customer_column is not None:
                grouped = data.groupby(group_column, dropna=False)[customer_column].nunique().sort_values(ascending=False)
                result_label = "Unique customers"
            else:
                grouped = data.groupby(group_column, dropna=False)[numeric_measure].count().sort_values(ascending=False)
                result_label = "Records (customer ID column not found)"
        else:
            if wants_count:
                grouped = data.groupby(group_column, dropna=False).size().sort_values(ascending=wants_lowest)
                result_label = "Record count"
            elif wants_average:
                grouped = data.groupby(group_column, dropna=False)[numeric_measure].mean()
                result_label = f"Average {numeric_measure}"
                grouped = grouped.sort_values(ascending=wants_lowest)
            elif wants_median:
                grouped = data.groupby(group_column, dropna=False)[numeric_measure].median()
                result_label = f"Median {numeric_measure}"
                grouped = grouped.sort_values(ascending=wants_lowest)
            else:
                grouped = data.groupby(group_column, dropna=False)[numeric_measure].sum()
                result_label = f"Total {numeric_measure}"
                grouped = grouped.sort_values(ascending=wants_lowest)

        if grouped.empty:
            return "I couldn't calculate a group comparison because there are no usable values."
        top_name = grouped.index[0]
        top_value = grouped.iloc[0]
        table = grouped.rename(result_label).head(15).to_frame().to_markdown()
        return (
            f"**{top_name}** has the {'lowest' if wants_lowest else 'highest'} {result_label.lower()}: "
            f"**{format_number(top_value)}**.\n\n"
            f"Here are the top groups from the actual data:\n\n{table}"
        )

    if numeric_measure is not None:
        values = data[numeric_measure].dropna()
        if values.empty:
            return f"The column **{numeric_measure}** has no numeric values to calculate."
        if wants_average:
            return f"The average **{numeric_measure}** is **{format_number(values.mean())}**."
        if wants_median:
            return f"The median **{numeric_measure}** is **{format_number(values.median())}**."
        if wants_lowest:
            return f"The lowest **{numeric_measure}** is **{format_number(values.min())}**."
        if any(word in question_words for word in ["highest", "maximum", "largest", "max"]):
            return f"The highest **{numeric_measure}** is **{format_number(values.max())}**."
        if any(word in question_words for word in ["total", "sum"]):
            return f"The total **{numeric_measure}** is **{format_number(values.sum())}**."
        return (
            f"For **{numeric_measure}**: total **{format_number(values.sum())}**, "
            f"average **{format_number(values.mean())}**, median **{format_number(values.median())}**, "
            f"minimum **{format_number(values.min())}**, maximum **{format_number(values.max())}**."
        )

    return (
        "I can answer common questions without an API key, but I couldn't match this question "
        "to the available columns. Try naming the column in your question. Examples: "
        "'What is the total transaction amount?', 'Which age group has the highest total amount?', "
        "'Which age group has the most unique customers?', or 'How many duplicate rows are there?'"
    )


# -----------------------------------------------------------------------------
# 4. OPTIONAL QUESTION-ANSWERING FEATURE
# -----------------------------------------------------------------------------


def answer_data_question(question, data, api_key):
    """Translate a natural-language question into a validated, read-only query."""
    if not api_key:
        return answer_question_without_api(question, data)

    try:
        from openai import OpenAI
        import duckdb
        import sqlglot
        from sqlglot import exp
    except ImportError as error:
        missing_package = str(error).split("'")[-2] if "'" in str(error) else "a required package"
        return (
            f"The AI question feature needs {missing_package}. Install the updated "
            "requirements.txt and restart the app. You can still use free local questions without an API key."
        )

    database_connection = None
    try:
        # Only column names and data types are sent to the AI. The uploaded rows stay local.
        schema = [
            {"column": str(column), "type": str(data[column].dtype)}
            for column in data.columns
        ]
        openai_client = OpenAI(api_key=api_key, timeout=30, max_retries=1)
        database_connection = duckdb.connect(database=":memory:")
        database_connection.execute("SET enable_external_access = false")
        database_connection.register("dataset", data)

        prompt = f"""
You are the query planner for Analyst AI. Translate the user's question into ONE
DuckDB SELECT statement using only the in-memory table named dataset.
Schema (JSON): {schema}
Question: {question}

Rules:
- Return SQL only; no markdown fences or explanation.
- Use exact column names, double-quoted where needed.
- Never invent columns, values, or business definitions.
- For 'most customers', count distinct customer IDs if a customer ID column exists;
  otherwise count rows and make that limitation clear in the final answer.
- Distinguish transaction count, distinct customer count, total amount and average amount.
- For comparisons, group by the relevant category and sort in the requested direction.
- If the question cannot be answered from the schema, return: SELECT 'INSUFFICIENT_DATA' AS status
- Do not use external files, URLs, extensions, pragmas, or non-SELECT statements.
"""
        response = openai_client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": "You generate precise DuckDB SELECT queries. Output SQL only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
        )
        sql_query = (response.choices[0].message.content or "").strip()
        sql_query = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql_query, flags=re.IGNORECASE).strip()

        # Parse the SQL rather than relying on keyword matching alone.
        parsed = sqlglot.parse(sql_query, read="duckdb")
        if len(parsed) != 1 or not isinstance(parsed[0], exp.Select):
            return "I couldn't safely interpret that as one read-only SELECT query. Try rephrasing it."
        referenced_tables = {table.name.lower() for table in parsed[0].find_all(exp.Table)}
        if referenced_tables - {"dataset"}:
            return "The generated query tried to access something outside your uploaded dataset, so it was blocked."
        if not referenced_tables:
            # Allow the explicit insufficient-data response, but no unrelated constant-only queries.
            if "INSUFFICIENT_DATA" not in sql_query:
                return "The query did not reference your uploaded dataset, so it was blocked."

        # Bound result size to keep the app responsive and avoid huge answer tables.
        bounded_query = f"SELECT * FROM ({sql_query.rstrip(';')}) AS analyst_result LIMIT 1000"
        query_result = database_connection.execute(bounded_query).df()

        if "status" in query_result.columns and not query_result.empty and query_result.iloc[0]["status"] == "INSUFFICIENT_DATA":
            return (
                "I can't answer that accurately from the columns in this dataset. "
                "The information needed may not be present, or the relevant field may need cleaning."
            )
        if query_result.empty:
            result_text = "The query ran successfully, but no matching rows were found."
        else:
            result_text = query_result.to_markdown(index=False)

        return (
            "**Answer from your uploaded data**\n\n"
            + result_text
            + "\n\n<details><summary>How Analyst AI calculated this</summary>\n\n```sql\n"
            + sql_query
            + "\n```\n\nThe calculation ran locally against your uploaded dataset. "
            "Only the column names and data types were sent to the AI to interpret your question.\n\n</details>"
        )

    except Exception as error:
        error_name = type(error).__name__
        error_message = str(error).lower()
        if "authentication" in error_message or "api key" in error_message or "401" in error_message:
            return "Your API key wasn't accepted. Check that it is active and copied correctly."
        if "rate limit" in error_message or "429" in error_message:
            return "The AI service is temporarily rate-limited. Wait a little and try again."
        if "insufficient_quota" in error_message or "billing" in error_message or "quota" in error_message:
            return "The API account may have no available credits. Check its billing or usage limits."
        if error_name in {"ParserError", "ParseError"}:
            return "I couldn't turn that question into a valid query. Try asking it another way or name the relevant columns."
        return f"I couldn't complete that analysis ({error_name}). Your original data has not been changed."

    finally:
        if database_connection is not None:
            database_connection.close()


# -----------------------------------------------------------------------------
# 5. FILE UPLOAD AND DATA PREPARATION
# -----------------------------------------------------------------------------

with st.sidebar:
    st.markdown("<div class='aa-kicker'>ANALYST AI / WORKSPACE</div>", unsafe_allow_html=True)
    st.header("Your workspace")
    uploaded_files = st.file_uploader(
        "Upload dataset(s) (CSV / Excel)",
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=True,
        key="analyst_ai_data_uploads",
        help="Upload one file for single-dataset analysis, or two files to combine transaction and customer data.",
    )
    st.divider()
    st.caption(
        "One file: analyse it on its own. Two files: connect them using a shared ID "
        "to analyse the combined dataset."
    )
    api_key = st.text_input(
        "OpenAI API key (optional)",
        type="password",
        help="Only needed for more flexible AI-generated question interpretation. Keep your key private.",
    )

if not uploaded_files:
    st.markdown(
        """
        <div class="aa-hero">
          <div class="aa-kicker">Start with your data</div>
          <div style="font-size:1.55rem;font-weight:700;color:#fff;margin:.45rem 0">Your next insight starts here.</div>
          <div class="aa-subtitle">Upload one CSV or Excel file to explore it independently, or add a second file to connect related datasets.</div>
          <span class="aa-pill">CSV · XLSX · XLS</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("Use the upload area in the left sidebar to begin.")
    st.stop()

if len(uploaded_files) > 2:
    st.warning("For now, upload one dataset or two datasets to combine. Please remove any extra files.")
    st.stop()

loaded_tables = {}
for uploaded_item in uploaded_files:
    try:
        loaded_tables[uploaded_item.name] = read_uploaded_file(
            uploaded_item.getvalue(), uploaded_item.name
        )
    except Exception as error:
        st.sidebar.error(f"Couldn't read {uploaded_item.name}: {error}")

if len(loaded_tables) != len(uploaded_files):
    st.error("Please check that the uploaded dataset(s) are readable.")
    st.stop()

file_names = list(loaded_tables.keys())
join_key = ""
join_how = "single"

if len(loaded_tables) == 1:
    first_name = file_names[0]
    original_data = loaded_tables[first_name].copy()
    source_label = first_name
    st.sidebar.success(f"Single-file mode: {first_name}")
else:
    first_name, second_name = file_names[0], file_names[1]
    first_table, second_table = loaded_tables[first_name], loaded_tables[second_name]

    with st.sidebar:
        st.markdown("**Connect the two datasets**")
        st.caption(f"First file: {first_name} ({len(first_table):,} rows)")
        st.caption(f"Second file: {second_name} ({len(second_table):,} rows)")
        common_columns = [c for c in first_table.columns if c in second_table.columns]
        likely_keys = [
            c for c in common_columns
            if any(term in str(c).lower() for term in ["id", "client", "customer", "account", "card_num"])
        ]
        key_options = likely_keys if likely_keys else common_columns
        if not key_options:
            st.error("No identically named columns found. Rename the matching ID columns so they have the same name, or upload just one file.")
            st.stop()
        join_key = st.selectbox("Choose the shared customer / ID column", key_options)
        join_type = st.selectbox("How should rows be matched?", ["Keep all transactions (recommended)", "Keep matched rows only", "Keep all rows from both files"])

    join_how = {
        "Keep all transactions (recommended)": "left",
        "Keep matched rows only": "inner",
        "Keep all rows from both files": "outer",
    }[join_type]
    original_data = pd.merge(
        first_table,
        second_table,
        on=join_key,
        how=join_how,
        suffixes=("_transaction", "_customer"),
    )
    source_label = f"{first_name} + {second_name} (joined on {join_key})"
    if original_data.empty:
        st.error("The two files produced no matching rows. Check the selected ID column, or upload one file to analyse it separately.")
        st.stop()

if original_data.empty:
    st.error("The selected dataset has no rows to analyse.")
    st.stop()

# A changed upload or file combination starts with a fresh working copy.
source_signature = "|".join(
    item.name + hashlib.md5(item.getvalue()).hexdigest() for item in uploaded_files
) + str(join_key) + str(join_how) + str(original_data.shape)
if st.session_state.get("current_file_signature") != source_signature:
    st.session_state["current_file_signature"] = source_signature
    st.session_state["cleaned_data"] = original_data.copy()
    # Added dashboard visuals belong to a particular dataset; avoid stale fields on a new upload.
    st.session_state["aa_custom_dashboard_specs"] = []

working_data = st.session_state["cleaned_data"]
st.success(
    f"Workspace ready  ·  **{source_label}**  ·  {len(original_data):,} rows  ·  {len(original_data.columns):,} columns"
)

# -----------------------------------------------------------------------------
# 6. THE SIX WORKSPACE SECTIONS
# -----------------------------------------------------------------------------

workspace_tabs = st.tabs(
    [
        "Overview",
        "Automatic analysis",
        "Custom analysis",
        "Clean data",
        "Ask your data",
        "Download",
    ]
)


# TAB 1 - OVERVIEW
with workspace_tabs[0]:
    show_professional_dashboard(working_data)

    st.divider()
    st.markdown("### Dataset overview & quality")
    overview_boxes = st.columns(4)
    overview_boxes[0].metric("Rows", f"{len(original_data):,}")
    overview_boxes[1].metric("Columns", f"{len(original_data.columns):,}")
    overview_boxes[2].metric("Duplicate rows", f"{int(original_data.duplicated().sum()):,}")
    overview_boxes[3].metric("Missing cells", f"{int(original_data.isna().sum().sum()):,}")

    st.markdown("#### Column profile")
    st.dataframe(
        make_column_profile(original_data),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Data preview")
    st.dataframe(
        original_data.head(20),
        use_container_width=True,
    )


# TAB 2 - AUTOMATIC ANALYSIS
with workspace_tabs[1]:
    st.subheader("Automatic analysis")
    st.write(
        "Analyst AI checks the columns and chooses useful descriptive analyses. "
        "You do not need to select fields first."
    )
    show_automatic_analysis(working_data)


# TAB 3 - CUSTOM ANALYSIS
with workspace_tabs[2]:
    st.subheader("Custom analysis")
    st.write("Choose the number you want to analyse and how you want to compare it.")

    numeric_columns = get_numeric_columns(working_data)
    grouping_columns = [
        column for column in working_data.columns
        if working_data[column].nunique(dropna=True) <= 100
    ]

    if not numeric_columns:
        st.info("No numeric columns are available for metric-based analysis.")
    else:
        suggested_amount = find_likely_amount_column(numeric_columns)
        default_metric_position = (
            numeric_columns.index(suggested_amount)
            if suggested_amount in numeric_columns
            else 0
        )

        selected_metric = st.selectbox(
            "Metric / numeric column",
            numeric_columns,
            index=default_metric_position,
        )
        selected_calculation = st.selectbox(
            "Calculation",
            ["Sum", "Average", "Median", "Minimum", "Maximum", "Count", "Distinct count"],
        )
        selected_group = st.selectbox(
            "Group by",
            ["(No grouping)"] + grouping_columns,
        )
        selected_chart = st.selectbox(
            "Visualisation",
            ["Bar chart", "Line chart", "Box plot", "Histogram"],
        )

        if st.button("Run custom analysis", type="primary"):
            calculation_functions = {
                "Sum": "sum", "Average": "mean", "Median": "median",
                "Minimum": "min", "Maximum": "max", "Count": "count",
                "Distinct count": "nunique",
            }
            calculation_name = calculation_functions[selected_calculation]

            if selected_group == "(No grouping)":
                result = working_data[selected_metric].agg(calculation_name)
                st.metric(f"{selected_calculation} of {selected_metric}", format_number(result))

                if selected_chart == "Histogram":
                    chart = px.histogram(
                        working_data,
                        x=selected_metric,
                        title=f"Distribution of {selected_metric}",
                    )
                    st.plotly_chart(chart, use_container_width=True)
                else:
                    st.info("Choose a grouping column to create a comparison chart.")

            else:
                grouped_results = working_data.groupby(
                    selected_group,
                    dropna=False,
                )[selected_metric].agg(calculation_name).reset_index(
                    name=selected_calculation
                )
                grouped_results = grouped_results.sort_values(
                    selected_calculation,
                    ascending=False,
                )

                st.dataframe(
                    grouped_results,
                    use_container_width=True,
                    hide_index=True,
                )

                if selected_chart == "Bar chart":
                    chart = px.bar(
                        grouped_results.head(30),
                        x=selected_group,
                        y=selected_calculation,
                        title=f"{selected_calculation} of {selected_metric} by {selected_group}",
                    )
                elif selected_chart == "Line chart":
                    chart = px.line(
                        grouped_results.head(100),
                        x=selected_group,
                        y=selected_calculation,
                        markers=True,
                        title=f"{selected_calculation} of {selected_metric} by {selected_group}",
                    )
                elif selected_chart == "Box plot":
                    chart = px.box(
                        working_data,
                        x=selected_group,
                        y=selected_metric,
                        title=f"Distribution of {selected_metric} across {selected_group}",
                    )
                else:
                    chart = px.histogram(
                        working_data,
                        x=selected_metric,
                        title=f"Distribution of {selected_metric}",
                    )

                st.plotly_chart(chart, use_container_width=True)
                st.caption(
                    f"Calculated from {len(working_data):,} rows. "
                    "Missing metric values are excluded from these calculations."
                )


# TAB 4 - CLEAN DATA
with workspace_tabs[3]:
    st.subheader("Data cleaning workspace")
    st.write("First inspect the issues, then choose exactly what you want Analyst AI to change.")
    cleaning_issues = find_cleaning_issues(working_data)

    if cleaning_issues.empty:
        st.success("No missing values, extra text spaces or exact duplicate rows were detected by the basic checks.")
    else:
        st.markdown("#### Issues detected")
        st.dataframe(cleaning_issues, use_container_width=True, hide_index=True)

    st.caption("All actions apply to a working copy. Your original uploaded file is not changed.")

    with st.expander("1. Handle missing / null values", expanded=True):
        missing_columns = [column for column in working_data.columns if working_data[column].isna().any()]
        if not missing_columns:
            st.success("There are no missing values in the current working dataset.")
            missing_actions = {}
            custom_missing_values = {}
        else:
            st.write("Choose an action separately for each column with missing values.")
            missing_actions = {}
            custom_missing_values = {}
            for column in missing_columns:
                missing_count = int(working_data[column].isna().sum())
                st.markdown(f"**{column}** — {missing_count:,} missing ({missing_count / len(working_data) * 100:.1f}%)")
                numeric = pd.api.types.is_numeric_dtype(working_data[column])
                choices = ["Leave unchanged", "Remove rows"]
                if numeric:
                    choices += ["Fill with mean", "Fill with median"]
                choices += ["Fill with mode", "Fill with custom value"]
                action = st.selectbox("Action", choices, key=f"missing_action_{column}")
                if action != "Leave unchanged":
                    missing_actions[column] = action
                if action == "Fill with custom value":
                    custom_missing_values[column] = st.text_input("Value to insert", key=f"missing_custom_{column}")

    with st.expander("2. Standardise text formats"):
        trim_spaces = st.checkbox("Remove extra spaces before / after text", value=True)
        text_case = st.selectbox("Text case", ["Keep original", "lowercase", "UPPERCASE", "Title Case"])

    with st.expander("3. Standardise date and number formats"):
        st.caption("Choose columns that look like dates or numbers but are currently stored as text. Values that cannot be converted become missing, so inspect the result afterwards.")
        text_columns = working_data.select_dtypes(include=["object", "string"]).columns.tolist()
        date_columns = st.multiselect("Convert text columns to dates", text_columns)
        number_columns = st.multiselect("Convert text columns to numbers", text_columns)

    with st.expander("4. Remove duplicates or columns"):
        remove_duplicates = st.checkbox("Remove exact duplicate rows", value=False)
        remove_columns = st.multiselect("Remove columns you do not need", list(working_data.columns))

    if st.button("Apply selected cleaning", type="primary"):
        options = {
            "trim_spaces": trim_spaces,
            "text_case": text_case,
            "missing_actions": missing_actions,
            "custom_missing_values": custom_missing_values,
            "remove_duplicates": remove_duplicates,
            "date_columns": date_columns,
            "number_columns": number_columns,
            "remove_columns": remove_columns,
        }
        cleaned_data, change_log = clean_data(working_data, options)
        st.session_state["cleaned_data"] = cleaned_data
        if change_log:
            st.success("Cleaning applied to your working dataset.")
            for change in change_log:
                st.write("• " + change)
        else:
            st.info("No changes were selected, so the data was left as it is.")

    current_data = st.session_state["cleaned_data"]
    st.markdown("#### Current working dataset")
    result_boxes = st.columns(3)
    result_boxes[0].metric("Rows", f"{len(current_data):,}")
    result_boxes[1].metric("Columns", f"{len(current_data.columns):,}")
    result_boxes[2].metric("Missing cells", f"{int(current_data.isna().sum().sum()):,}")
    st.dataframe(current_data.head(20), use_container_width=True)


# TAB 5 - ASK YOUR DATA
with workspace_tabs[4]:
    st.subheader("Ask questions about your dataset")
    st.caption(
        "Local question mode is free and works without an API key for common analysis questions. "
        "Add an OpenAI key only when you want more flexible natural-language interpretation; API usage may cost money."
    )

    numeric_for_questions = get_numeric_columns(working_data)
    category_for_questions = get_category_columns(working_data)
    amount_for_questions = find_likely_amount_column(numeric_for_questions)
    question_ideas = []
    if amount_for_questions and category_for_questions:
        question_ideas.append(f"Which {category_for_questions[0]} has the highest total {amount_for_questions}?")
        question_ideas.append(f"What is the average {amount_for_questions} by {category_for_questions[0]}?")
    if category_for_questions:
        question_ideas.append(f"How many records are there in each {category_for_questions[0]}?")
    if amount_for_questions:
        question_ideas.append(f"What is the total and average {amount_for_questions}?")
    question_ideas.extend(["Which columns have missing values?", "How many duplicate rows are there?"])
    st.markdown("**Questions to explore in this dataset**")
    for idea in question_ideas[:4]:
        st.caption("• " + idea)
    st.caption("With an API key, ask open-ended questions in your own words. Without one, common calculations work locally.")
    user_question = st.text_area(
        "Your question",
        placeholder="Which age group has the highest total transaction amount?",
    )

    if st.button(
        "Analyse question",
        type="primary",
        disabled=not user_question.strip(),
    ):
        with st.spinner("Checking your data..."):
            question_answer = answer_data_question(user_question, working_data, api_key.strip())
            st.markdown(question_answer)


# TAB 6 - DOWNLOAD
with workspace_tabs[5]:
    st.subheader("Download your results")

    st.download_button(
        "Download working dataset as CSV",
        data=working_data.to_csv(index=False).encode("utf-8"),
        file_name="analyst_ai_cleaned.csv",
        mime="text/csv",
    )

    excel_file = io.BytesIO()

    with pd.ExcelWriter(excel_file, engine="openpyxl") as excel_writer:
        working_data.to_excel(
            excel_writer,
            index=False,
            sheet_name="Data",
        )
        make_column_profile(working_data).to_excel(
            excel_writer,
            index=False,
            sheet_name="Profile",
        )

    st.download_button(
        "Download Excel workbook",
        data=excel_file.getvalue(),
        file_name="analyst_ai_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.caption(
        "The exports contain your current working dataset and its column profile."
    )
