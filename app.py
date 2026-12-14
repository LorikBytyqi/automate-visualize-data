"""Automate and Visualize Your Data - Streamlit dashboard.
Run locally:  streamlit run app.py
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")  # headless backend for servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

SAMPLE_PATH = Path(__file__).parent / "sample_data.csv"
MAX_POINTS = 500   # row cap for swarm/strip plots
TOP_N = 12         # most categories drawn on one axis
COLOR = "#1f6f8b"

st.set_page_config(page_title="Automate and Visualize Your Data", layout="wide")
sns.set_theme(style="whitegrid", palette="deep")


# ---------- Loading and preparation ----------
@st.cache_data(show_spinner=False)
def load_csv(source):
    """Read a CSV from a path or upload, falling back to Latin-1."""
    try:
        return pd.read_csv(source)
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, encoding="latin-1")


@st.cache_data(show_spinner=False)
def prepare(raw):
    """Parse date columns and derive numeric features from dates and yes/no flags."""
    df = raw.replace([np.inf, -np.inf], np.nan).copy()
    df.columns = df.columns.astype(str)
    derived = []

    def add(name, values):
        if name not in df.columns:
            df[name] = values
            derived.append(name)

    for col in list(df.columns):
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        text = df[col].dropna().astype(str).str.strip()
        if text.empty:
            continue
        # Date detection: values must look like dates and mostly parse
        if text.str.contains(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}").mean() >= 0.9:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(df[col], errors="coerce", format="mixed", utc=True)
            parsed = parsed.dt.tz_localize(None)
            if parsed.notna().sum() >= 0.9 * len(text):
                df[col] = parsed
                add(f"{col}_year", parsed.dt.year)
                add(f"{col}_month", parsed.dt.month)
                add(f"{col}_age_days", (parsed.max() - parsed).dt.days)
                continue
        lowered = df[col].astype(str).str.strip().str.lower()
        if set(text.str.lower()) <= {"yes", "no", "true", "false"}:
            add(f"{col}_flag", lowered.map({"yes": 1, "true": 1, "no": 0, "false": 0}))
    return df, derived


def column_types(df):
    """Split columns into numeric, categorical and datetime lists."""
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    nums = [c for c in df.columns if c not in dates and df[c].notna().any()
            and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]
    cats = []
    for c in df.columns:
        if c in dates:
            continue
        n = df[c].nunique()
        is_id = n > 50 and n > 0.9 * len(df)  # skip ID-like columns
        if n and not is_id and (c not in nums or n <= 12):
            cats.append(c)
    return nums, cats, dates


# ---------- Helpers ----------
def pick(label, options, key, index=0):
    return st.selectbox(label, options, index=min(index, len(options) - 1),
                        key=f"{data_id}_{key}")


def pick_hue(cats, key):
    options = ["None"] + [c for c in cats if df[c].nunique() <= 10]
    choice = pick("Color by (hue)", options, key)
    return None if choice == "None" else choice


def top_categories(data, col):
    """Keep the most frequent categories and make their labels strings."""
    data = data.dropna(subset=[col]).copy()
    data[col] = data[col].astype(str)
    return data[data[col].isin(data[col].value_counts().head(TOP_N).index)]


def show(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ---------- Charts ----------
def line_chart():
    c1, c2, c3 = st.columns(3)
    with c1:
        x = pick("X-axis", dates + ["Row order"] + nums, "lx")
    with c2:
        y = pick("Y-axis", ["Row count"] + [n for n in nums if n != x], "ly")
    with c3:
        if x in dates:
            freq = pick("Group by", ["Month", "Week", "Day", "Year"], "lf")
        agg = pick("Aggregate", ["mean", "sum", "median"], "la")
    values = pd.Series(1, index=df.index) if y == "Row count" else df[y]
    if y == "Row count":
        agg = "sum"
    if x in dates:
        keys = df[x].dt.to_period({"Month": "M", "Week": "W", "Day": "D", "Year": "Y"}[freq])
        keys = keys.dt.start_time
    elif x == "Row order":
        keys = pd.Series(np.arange(len(df)), index=df.index)
    else:
        keys = df[x]
    series = values.groupby(keys).agg(agg).dropna()
    if series.empty:
        return st.info("No values to plot for this selection.")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.lineplot(x=series.index, y=series.to_numpy(), ax=ax, color=COLOR,
                 marker="o" if len(series) <= 60 else None)
    ax.set(xlabel=x, ylabel=y if y == "Row count" else f"{agg} of {y}")
    fig.autofmt_xdate()
    show(fig)


def bar_chart():
    if not cats:
        return st.info("A bar chart needs a categorical column.")
    c1, c2, c3 = st.columns(3)
    with c1:
        x = pick("Category (X-axis)", cats, "bx", cats.index("region") if "region" in cats else 0)
    with c2:
        y = pick("Value (Y-axis)", ["Row count"] + [n for n in nums if n != x], "by")
    with c3:
        agg = pick("Aggregate", ["mean", "sum", "median"], "ba")
        hue = pick_hue(cats, "bh")
    data = top_categories(df, x)
    keys = list(dict.fromkeys([x] + ([hue] if hue else [])))
    if y == "Row count":
        table = data.groupby(keys, dropna=False).size()
    else:
        table = data.groupby(keys, dropna=False)[y].agg(agg)
    table = table.rename("__value").reset_index().dropna(subset=["__value"])
    if table.empty:
        return st.info("No values to plot for this selection.")
    if hue:
        table[hue] = table[hue].astype(str)
    order = table.groupby(x)["__value"].sum().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.barplot(data=table, x=x, y="__value", hue=hue, order=order, ax=ax,
                errorbar=None, **({} if hue else {"color": COLOR}))
    ax.set_ylabel(y if y == "Row count" else f"{agg} of {y}")
    ax.tick_params(axis="x", rotation=35)
    show(fig)


def heatmap():
    usable = [n for n in nums if df[n].nunique() > 1]
    if len(usable) < 2:
        return st.info("A heatmap needs at least two numeric columns that vary.")
    chosen = st.multiselect("Columns", usable, default=usable[:10], key=f"{data_id}_hm")
    if len(chosen) < 2:
        return st.info("Select at least two columns.")
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(df[chosen].corr(), annot=True, fmt=".2f", cmap="vlag",
                vmin=-1, vmax=1, ax=ax)
    show(fig)


def scatter_plot():
    if len(nums) < 2:
        return st.info("A scatter plot needs at least two numeric columns.")
    c1, c2, c3 = st.columns(3)
    with c1:
        x = pick("X-axis", nums, "sx")
    with c2:
        y = pick("Y-axis", [n for n in nums if n != x], "sy")
    with c3:
        hue = pick_hue([c for c in cats if c not in (x, y)], "sh")
    data = df[[x, y] + ([hue] if hue else [])].dropna(subset=[x, y])
    if data.empty:
        return st.info("No rows have both values.")
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.scatterplot(data=data, x=x, y=y, hue=hue, alpha=0.65, ax=ax)
    if data[x].nunique() > 1:
        sns.regplot(data=data, x=x, y=y, scatter=False, color="#333333", ax=ax)
    show(fig)


def distribution():
    if not nums:
        return st.info("A distribution plot needs a numeric column.")
    c1, c2, c3 = st.columns(3)
    with c1:
        x = pick("Column", nums, "dx")
    with c2:
        hue = pick_hue([c for c in cats if c != x], "dh")
    with c3:
        bins = st.slider("Bins", 5, 60, 25, key=f"{data_id}_bins")
    data = df.dropna(subset=[x])
    if data.empty:
        return st.info("This column has no values.")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.histplot(data=data, x=x, hue=hue, bins=bins, ax=ax,
                 kde=data[x].nunique() > 1)
    show(fig)


def category_scatter():
    if not cats or not nums:
        return st.info("This plot needs a categorical and a numeric column.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        x = pick("Category (X-axis)", cats, "cx", cats.index("region") if "region" in cats else 0)
    ys = [n for n in nums if n != x]
    if not ys:
        return st.info("Choose a different category.")
    with c2:
        y = pick("Value (Y-axis)", ys, "cy",
                 next((i for i, n in enumerate(ys) if n.endswith("age_days")), 0))
    with c3:
        hue = pick_hue([c for c in cats if c != y], "ch")
    with c4:
        kind = pick("Plot type", ["Strip", "Swarm"], "ck")
    data = top_categories(df.dropna(subset=[y]), x)
    if data.empty:
        return st.info("No values to plot for this selection.")
    if len(data) > MAX_POINTS:
        data = data.sample(MAX_POINTS, random_state=42)
        st.caption(f"Showing a random sample of {MAX_POINTS} rows.")
    fig, ax = plt.subplots(figsize=(12, 5))
    plot = sns.swarmplot if kind == "Swarm" else sns.stripplot
    plot(data=data, x=x, y=y, hue=hue, size=3, ax=ax, **({} if hue else {"color": COLOR}))
    ax.tick_params(axis="x", rotation=35)
    show(fig)


# ---------- Page ----------
st.title("Automate and Visualize Your Data")
upload = st.sidebar.file_uploader("Upload a CSV file", type="csv")

try:
    if upload is not None:
        raw, data_id, name = load_csv(upload), upload.file_id, upload.name
    else:
        raw, data_id, name = load_csv(SAMPLE_PATH), "sample", SAMPLE_PATH.name
except FileNotFoundError:
    st.error("sample_data.csv is missing. Add it next to app.py or upload a CSV.")
    st.stop()
except Exception as exc:
    st.error(f"Could not read this CSV: {exc}")
    st.stop()

if raw.empty:
    st.warning("This file has no data rows. Upload a different CSV.")
    st.stop()

full, derived = prepare(raw)
nums, cats, dates = column_types(full)

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
df = full
for col in st.sidebar.multiselect("Columns to filter", cats + dates + nums, key=f"{data_id}_f"):
    key = f"{data_id}_f_{col}"
    if col in dates:
        lo, hi = full[col].min().date(), full[col].max().date()
        picked = st.sidebar.date_input(col, (lo, hi), lo, hi, key=key)
        if len(picked) == 2 and tuple(picked) != (lo, hi):
            df = df[df[col].dt.date.between(*picked)]
    elif col in cats and full[col].nunique() <= 100:
        options = sorted(full[col].dropna().astype(str).unique())
        picked = st.sidebar.multiselect(col, options, key=key, placeholder="All values")
        if picked:
            df = df[df[col].astype(str).isin(picked)]
    elif col in nums and full[col].nunique() > 1:
        lo, hi = float(full[col].min()), float(full[col].max())
        picked = st.sidebar.slider(col, lo, hi, (lo, hi), key=key)
        if picked != (lo, hi):
            df = df[df[col].between(*picked)]
    else:
        st.sidebar.caption(f"{col} has too few or too many values to filter.")

# ---------- Summary and preview ----------
st.caption(f"Data source: {name}")
m1, m2, m3 = st.columns(3)
m1.metric("Rows", f"{len(df):,}", help=f"{len(full):,} before filters")
m2.metric("Columns", raw.shape[1])
m3.metric("Missing values", f"{int(raw.loc[df.index].isna().sum().sum()):,}")

if df.empty:
    st.warning("No rows match these filters. Widen a filter to see charts.")
    st.stop()

with st.expander("Data preview", expanded=True):
    st.dataframe(df[list(raw.columns.astype(str))].head(1000), width="stretch")
    if derived:
        st.caption("Calculated for charting: " + ", ".join(derived) +
                   ". Age is counted back from the latest date in the column.")

CHARTS = {"Line": line_chart, "Bar": bar_chart, "Heatmap": heatmap,
          "Scatter": scatter_plot, "Distribution": distribution,
          "Category scatter": category_scatter}
for tab, draw in zip(st.tabs(list(CHARTS)), CHARTS.values()):
    with tab:
        try:
            draw()
        except Exception as exc:  # one bad selection must not take down the page
            plt.close("all")
            st.error(f"This chart can't be drawn with these columns: {exc}")
