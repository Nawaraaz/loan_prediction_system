# streamlit_app.py
import sys
import os
from typing import Tuple, Dict
import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO

# allow import from project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))

from model.explain_engine import explain_prediction

st.set_page_config(page_title="Explainable Loan Risk Demo", layout="wide")

st.title("Explainable Loan Risk — Demo")

# =========================================================
# DATASET COLUMN DEFINITIONS
# =========================================================
GERMAN_COLS = {
    "status_account","month_duration","credit_history","purpose","credit_amount",
    "status_savings","years_employment","payment_to_income_ratio","status_and_sex",
    "secondary_obligor","residence_since","collateral","age","other_installment_plans",
    "housing","n_credits","job","n_guarantors","telephone","is_foreign_worker","target"
}

LENDING_CLUB_COLS = {
    "loan_amnt","term","int_rate","installment","grade","sub_grade","emp_length",
    "home_ownership","annual_inc","verification_status","issue_d","purpose","dti",
    "earliest_cr_line","open_acc","pub_rec","revol_bal","revol_util","total_acc",
    "initial_list_status","application_type","mort_acc","pub_rec_bankruptcies","target"
}

# =========================================================
# DATASET DETECTION
# =========================================================
def detect_dataset(df: pd.DataFrame) -> Tuple[str, Dict[str,float]]:
    cols = set([c.lower() for c in df.columns])
    g_ratio = len(cols & GERMAN_COLS) / max(1,len(GERMAN_COLS))
    l_ratio = len(cols & LENDING_CLUB_COLS) / max(1,len(LENDING_CLUB_COLS))
    scores = {"germancredit":g_ratio,"lendingclub":l_ratio}

    if l_ratio >= g_ratio:
        return "lendingclub", scores
    else:
        return "germancredit", scores

# =========================================================
# STRONG LENDINGCLUB NORMALIZATION (FIXES SHAP ERROR)
# =========================================================
def normalize_lendingclub(df: pd.DataFrame):

    df = df.copy()

    percent_cols = ["int_rate","revol_util"]
    for col in percent_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace("%","",regex=False)
                .str.strip()
            )
            df[col] = pd.to_numeric(df[col],errors="coerce")

    if "term" in df.columns:
        df["term"] = (
            df["term"]
            .astype(str)
            .str.replace("months","",regex=False)
            .str.strip()
        )
        df["term"] = pd.to_numeric(df["term"],errors="coerce")

    numeric_cols = [
        "loan_amnt","installment","annual_inc","dti","open_acc",
        "pub_rec","revol_bal","total_acc","mort_acc","pub_rec_bankruptcies"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col],errors="coerce")

    df.replace("",np.nan,inplace=True)

    return df

# =========================================================
# EXPLANATION RUNNER
# =========================================================
def run_explanations(df, dataset, n_samples):

    results = []

    for i in range(min(n_samples,len(df))):

        row = df.iloc[i].to_dict()

        try:
            res = explain_prediction(row,dataset)
            res["_row_index"] = i
            results.append(res)

        except Exception as e:
            results.append({
                "_row_index":i,
                "error":str(e)
            })

    return results

# =========================================================
# FILE UPLOAD
# =========================================================
uploaded = st.file_uploader("Upload CSV Dataset", type=["csv"])

if not uploaded:
    st.info("Upload a CSV to begin")
    st.stop()

# read csv safely
content = uploaded.read()
df = pd.read_csv(StringIO(content.decode("utf-8",errors="replace")))
df.columns = [c.strip() for c in df.columns]

# =========================================================
# DETECT DATASET
# =========================================================
dataset_detected, scores = detect_dataset(df)

if dataset_detected == "lendingclub":
    df = normalize_lendingclub(df)

# =========================================================
# DATASET OVERVIEW UI
# =========================================================
st.markdown("---")
st.header("Dataset Overview")

c1,c2,c3 = st.columns(3)
c1.metric("Rows",df.shape[0])
c2.metric("Columns",df.shape[1])
c3.metric("Detected Dataset",dataset_detected.upper())

st.subheader("Preview")
st.dataframe(df.head(10))

st.subheader("Columns")
st.write(", ".join(df.columns))

# =========================================================
# PREDICTION SECTION
# =========================================================
st.markdown("---")
st.header("Explainable Predictions")

dataset_choice = dataset_detected

n_samples = st.slider(
    "Rows to Explain",
    min_value=1,
    max_value=min(20,len(df)),
    value=3
)

if st.button("Run explanations"):

    ex_results = run_explanations(df,dataset_choice,n_samples)

    for res in ex_results:

        idx = res["_row_index"]
        st.markdown(f"### Row {idx}")

        if "error" in res:
            st.error(res["error"])
            continue

        left,right = st.columns([2,3])

        with left:

            st.metric("Risk Score",round(res["risk_score"],3))

            if res["risk_category"]=="High Risk":
                st.error("High Risk")
            elif res["risk_category"]=="Medium Risk":
                st.warning("Medium Risk")
            else:
                st.success("Low Risk")

            st.write("Prediction:",res["prediction"])
            st.write("Summary:",res["summary"])

            st.write("Advice:")
            for a in res["advice"]:
                st.write("•",a)

        with right:
            tr = pd.DataFrame(res["top_reasons"])
            st.bar_chart(tr.set_index("feature")["impact_value"])

        with st.expander("Full JSON"):
            st.json(res)

st.markdown("---")
st.caption("Tip: explain few rows only — SHAP is computationally heavy.")