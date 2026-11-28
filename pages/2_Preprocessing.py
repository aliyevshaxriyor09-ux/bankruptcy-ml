import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler

from utils import get_split

st.set_page_config(page_title="Preprocessing", layout="wide")
st.title("2. Preprocessing choices")

X_train, X_test, y_train, y_test = get_split()

st.markdown(
    "| Step | Choice | Why |\n|---|---|---|\n"
    "| Duplicates | 401 duplicate rows removed | Identical rows could land in both train and test |\n"
    "| Missing values | Dropped `Attr37` (44% missing); median imputation for the rest | Median is robust to outliers |\n"
    "| Scaling | `RobustScaler` (median and IQR) | Ratios contain extreme outliers |\n"
    "| Feature engineering | `n_missing` and `liabilities_exceed_assets` | Missingness and insolvency may signal distress |\n"
    "| Split | 80/20 stratified, `random_state=42` | Keeps the bankruptcy rate equal in both parts |\n"
    "| Leakage control | Imputer and scaler fitted on training data only | Test data must stay unseen |"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Training rows", f"{len(X_train):,}")
c2.metric("Test rows", f"{len(X_test):,}")
c3.metric("Bankruptcy rate (train)", f"{y_train.mean():.2%}")
c4.metric("Bankruptcy rate (test)", f"{y_test.mean():.2%}")

st.subheader("Try the choices on one feature")
feats = [c for c in X_train.columns if c.startswith("Attr")]
f = st.selectbox("Feature", feats, index=min(1, len(feats) - 1))
a, b = st.columns(2)
strategy = a.radio("Imputation", ["median", "mean"], horizontal=True)
scaler_name = b.radio("Scaling", ["RobustScaler", "StandardScaler", "None"], horizontal=True)

col = X_train[[f]]
imputer = SimpleImputer(strategy=strategy).fit(col)
filled = imputer.transform(col)
if scaler_name == "RobustScaler":
    out = RobustScaler().fit_transform(filled)
elif scaler_name == "StandardScaler":
    out = StandardScaler().fit_transform(filled)
else:
    out = filled

m1, m2 = st.columns(2)
m1.metric("Missing values in training data", int(col[f].isna().sum()))
m2.metric(f"Fill value ({strategy})", f"{imputer.statistics_[0]:.4f}")

before = pd.Series(col[f].dropna().to_numpy())
after = pd.Series(out.ravel())
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for ax, s, title in [(axes[0], before, "Before"), (axes[1], after, "After")]:
    lo, hi = s.quantile([0.01, 0.99])
    ax.hist(s.clip(lo, hi), bins=40)
    ax.set_title(f"{title} (clipped at 1st/99th percentile)")
st.pyplot(fig)
st.dataframe(pd.DataFrame({"before": before.describe(), "after": after.describe()}).round(3))
