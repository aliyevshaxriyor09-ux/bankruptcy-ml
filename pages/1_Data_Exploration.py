import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from utils import load_data

st.set_page_config(page_title="Data exploration", layout="wide")
st.title("1. Data exploration")

df = load_data()
horizons = sorted(df["horizon_year"].unique())
chosen = st.sidebar.multiselect("Forecast horizon (file)", horizons, default=horizons)
d = df[df["horizon_year"].isin(chosen)]
if d.empty:
    st.warning("Select at least one horizon in the sidebar.")
    st.stop()

st.write(f"**{d.shape[0]:,} companies, {d.shape[1]} columns** in the current selection.")
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Class balance", "Missing values", "Summary statistics", "Correlations", "Distributions"])

with tab1:
    counts = d["class"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(["0 = survived", "1 = bankrupt"], counts.values)
    ax.set_ylabel("Companies")
    st.pyplot(fig)
    st.write(f"Bankruptcy rate: **{d['class'].mean():.2%}**")
    st.write("Bankruptcy rate by forecast horizon:")
    st.dataframe(d.groupby("horizon_year")["class"].mean().rename("bankruptcy rate").to_frame())

with tab2:
    miss = (d.isna().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0].head(15)
    if miss.empty:
        st.write("No missing values.")
    else:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(miss.index[::-1], miss.values[::-1])
        ax.set_xlabel("% missing")
        st.pyplot(fig)

with tab3:
    st.dataframe(d.describe().T)

with tab4:
    corr = d.drop(columns=["horizon_year"]).corr()["class"].drop("class")
    corr = corr.sort_values(key=abs, ascending=False)
    n = st.slider("Number of features", 5, 30, 15)
    st.write("Features most correlated with bankruptcy:")
    st.dataframe(corr.head(n).rename("correlation with class").to_frame())
    top = corr.head(n).index.tolist() + ["class"]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(d[top].corr(), cmap="coolwarm", center=0, ax=ax)
    st.pyplot(fig)

with tab5:
    feats = [c for c in d.columns if c.startswith("Attr")]
    f = st.selectbox("Feature", feats)
    lo, hi = d[f].quantile([0.01, 0.99])
    tmp = d.assign(v=d[f].clip(lo, hi))
    st.caption("Values are clipped at the 1st and 99th percentile for readability; "
               "this creates spikes in the end bins.")
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for k, label in [(0, "survived"), (1, "bankrupt")]:
        ax.hist(tmp.loc[tmp["class"] == k, "v"].dropna(), bins=40, alpha=0.6,
                density=True, label=label)
    ax.legend()
    c1.pyplot(fig)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    sns.boxplot(data=tmp, x="class", y="v", ax=ax)
    c2.pyplot(fig)
