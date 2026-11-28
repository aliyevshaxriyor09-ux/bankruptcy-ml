import streamlit as st

from utils import load_data

st.set_page_config(page_title="Bankruptcy Prediction", page_icon="📉", layout="wide")

st.title("📉 Predicting Company Bankruptcy from Financial Ratios")
st.markdown(
    "Machine Learning and Data Analytics coursework. This app walks through the full "
    "pipeline: **data exploration → preprocessing → model training → evaluation**. "
    "Use the pages in the sidebar."
)

df = load_data()
c1, c2, c3 = st.columns(3)
c1.metric("Companies (after cleaning)", f"{len(df):,}")
c2.metric("Financial ratios", sum(c.startswith("Attr") for c in df.columns))
c3.metric("Bankruptcy rate", f"{df['class'].mean():.2%}")

st.subheader("About the data")
st.markdown(
    "- **Source:** UCI Machine Learning Repository, *Polish Companies Bankruptcy Data* "
    "(Zieba, Tomczak and Tomczak, 2016), CC BY 4.0.\n"
    "- **Task:** binary classification. `1` = company went bankrupt, `0` = it survived.\n"
    "- **Five files** correspond to five forecasting horizons (`horizon_year` 1 to 5).\n"
    "- **Main challenge:** severe class imbalance (about 1 bankrupt firm in 20), so "
    "accuracy is misleading. The app reports recall, precision, F1, ROC-AUC and PR-AUC."
)

st.subheader("How to use the app")
st.markdown(
    "1. **Data exploration:** class balance, missing values, correlations, distributions.\n"
    "2. **Preprocessing:** try imputation and scaling choices and see their effect.\n"
    "3. **Model training:** choose an algorithm, hyperparameters and an imbalance method, then train.\n"
    "4. **Evaluation:** compare every model you trained and move the decision threshold."
)
