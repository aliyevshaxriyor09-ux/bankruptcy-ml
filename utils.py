from pathlib import Path

import pandas as pd
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

DATA_PATH = Path(__file__).parent / "data" / "polish_clean.csv.gz"
IMBALANCE_OPTIONS = ["None", "Class weights", "SMOTE oversampling", "Random undersampling"]


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def get_split():
    # Same split as in the notebook: 80/20, stratified, random_state=42
    df = load_data()
    X = df.drop(columns=["class"])
    y = df["class"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def build_pipeline(model_name, imbalance, params):
    # Imputer and scaler are fitted on the training data only (inside the pipeline)
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", RobustScaler())]
    use_weights = imbalance == "Class weights"

    if model_name == "Logistic Regression":
        model = LogisticRegression(C=params["C"], max_iter=2000,
                                   class_weight="balanced" if use_weights else None)
    elif model_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=params["n_estimators"], max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"], n_jobs=-1, random_state=42,
            class_weight="balanced_subsample" if use_weights else None)
    else:
        model = HistGradientBoostingClassifier(
            learning_rate=params["learning_rate"], max_iter=params["max_iter"],
            max_depth=params["max_depth"], random_state=42,
            class_weight="balanced" if use_weights else None)

    # Resampling touches the training data only
    if imbalance == "SMOTE oversampling":
        steps.append(("smote", SMOTE(random_state=42)))
    elif imbalance == "Random undersampling":
        steps.append(("under", RandomUnderSampler(random_state=42)))

    steps.append(("model", model))
    return Pipeline(steps)


def compute_metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Recall (TPR)": recall_score(y_true, pred, zero_division=0),
        "TNR": tn / (tn + fp),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }
