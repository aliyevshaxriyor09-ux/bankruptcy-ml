import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from utils import compute_metrics

st.set_page_config(page_title="Evaluation", layout="wide")
st.title("4. Evaluation")

results = st.session_state.get("results", {})
if not results:
    st.info("Train at least one model on the **Model training** page first.")
    st.stop()

thr = st.slider("Decision threshold", 0.05, 0.95, 0.5, 0.01,
                help="Lower threshold: catches more bankruptcies but raises more false alarms.")
st.caption("In the notebook, the final model used a threshold of 0.218, chosen with "
           "cross-validation on the training data only.")

table = pd.DataFrame.from_dict(
    {k: compute_metrics(v["y_true"], v["proba"], thr) for k, v in results.items()}, orient="index")
st.dataframe(table.round(3))

name = st.selectbox("Confusion matrix for", list(results))
r = results[name]
pred = (r["proba"] >= thr).astype(int)
cm = confusion_matrix(r["y_true"], pred, labels=[0, 1])
fig, ax = plt.subplots(figsize=(4, 3.5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], ["pred survived", "pred bankrupt"])
ax.set_yticks([0, 1], ["actual survived", "actual bankrupt"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, int(cm[i, j]), ha="center", va="center")
st.pyplot(fig)

c1, c2 = st.columns(2)
fig, ax = plt.subplots(figsize=(5, 4))
for k, v in results.items():
    fpr, tpr, _ = roc_curve(v["y_true"], v["proba"])
    ax.plot(fpr, tpr, label=k)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves")
ax.legend(fontsize=6)
c1.pyplot(fig)

fig, ax = plt.subplots(figsize=(5, 4))
for k, v in results.items():
    p, rc, _ = precision_recall_curve(v["y_true"], v["proba"])
    ax.plot(rc, p, label=k)
ax.axhline(np.mean(next(iter(results.values()))["y_true"]), color="k", ls="--", alpha=0.4)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-recall curves")
ax.legend(fontsize=6)
c2.pyplot(fig)
