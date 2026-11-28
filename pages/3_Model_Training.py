import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from utils import IMBALANCE_OPTIONS, build_pipeline, compute_metrics, get_split

st.set_page_config(page_title="Model training", layout="wide")
st.title("3. Model training and inference")

X_train, X_test, y_train, y_test = get_split()

c1, c2 = st.columns(2)
model_name = c1.selectbox("Algorithm", ["Logistic Regression", "Random Forest", "Gradient Boosting"])
imbalance = c2.selectbox("Imbalance handling", IMBALANCE_OPTIONS,
                         help="Class weights: errors on bankrupt firms cost more. "
                              "SMOTE: synthetic bankrupt examples. "
                              "Undersampling: drop healthy examples. Training data only.")

params = {}
st.subheader("Hyperparameters")
if model_name == "Logistic Regression":
    params["C"] = st.select_slider("C", [0.001, 0.01, 0.1, 1, 10], value=0.01,
                                   help="Inverse regularisation strength. Smaller means stronger regularisation.")
elif model_name == "Random Forest":
    params["n_estimators"] = st.select_slider("n_estimators", [100, 200, 400], value=200,
                                              help="Number of trees.")
    params["max_depth"] = st.selectbox("max_depth", [None, 8, 12, 20], index=2,
                                       help="Maximum tree depth. None means unlimited.")
    params["min_samples_leaf"] = st.select_slider("min_samples_leaf", [1, 5, 10], value=5,
                                                  help="Minimum samples in a leaf. Larger values reduce overfitting.")
else:
    params["learning_rate"] = st.select_slider("learning_rate", [0.03, 0.05, 0.1, 0.2], value=0.1,
                                               help="Step size of each boosting round.")
    params["max_iter"] = st.select_slider("max_iter", [100, 200, 300], value=200,
                                          help="Number of boosting rounds.")
    params["max_depth"] = st.selectbox("max_depth", [None, 3, 6], index=1,
                                       help="Maximum depth of each tree. None means unlimited.")

if st.button("Train model", type="primary"):
    with st.spinner("Training..."):
        pipe = build_pipeline(model_name, imbalance, params)
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
    label = f"{model_name} | {imbalance}"
    st.session_state.setdefault("results", {})[label] = {"y_true": y_test.to_numpy(), "proba": proba}
    st.session_state["last_pipe"] = pipe
    st.session_state["last_label"] = label

if "last_pipe" in st.session_state:
    label = st.session_state["last_label"]
    st.success(f"Last trained model: {label}")
    r = st.session_state["results"][label]
    m = compute_metrics(r["y_true"], r["proba"], 0.5)
    st.write("Test-set metrics at threshold 0.5 (use the Evaluation page to change it):")
    st.dataframe(pd.DataFrame([m]).round(3))

    st.subheader("Inference on one test company")
    pipe = st.session_state["last_pipe"]
    idx = st.number_input("Test-set row", 0, len(X_test) - 1, 0)
    thr = st.slider("Alarm threshold", 0.05, 0.95, 0.5, 0.01)
    p = float(pipe.predict_proba(X_test.iloc[[int(idx)]])[0, 1])
    st.write(f"Predicted bankruptcy probability: **{p:.1%}** → "
             f"**{'BANKRUPT (alarm)' if p >= thr else 'not flagged'}**")
    st.write(f"Actual outcome: **{'bankrupt' if y_test.iloc[int(idx)] == 1 else 'survived'}**")
else:
    st.info("Choose settings and press **Train model**.")
