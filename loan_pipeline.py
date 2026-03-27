import pandas as pd
import numpy as np
import joblib
import shap

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score



DATA_PATH = "data/dataset.csv"   # change filename if needed


def load_data(path):
    df = pd.read_csv(path)
    return df


# 2. TARGET CLEANING
def clean_target(df):

    default_status = [
        "Charged Off",
        "Default",
        "Late (31-120 days)",
        "Late (16-30 days)"
    ]

    safe_status = ["Fully Paid"]

    df = df[df["loan_status"].isin(default_status + safe_status)]

    df["target"] = df["loan_status"].apply(
        lambda x: 1 if x in default_status else 0
    )

    return df


# 3. BASIC CLEANING
def basic_cleaning(df):

    # remove noisy columns
    drop_cols = ["emp_title", "title", "address", "loan_status"]
    df = df.drop(columns=drop_cols, errors="ignore")

        # ---------- TERM ----------
    df["term"] = df["term"].astype(str)
    df["term"] = df["term"].str.strip()                 # remove leading spaces
    df["term"] = df["term"].str.replace(" months", "", regex=False)
    df["term"] = df["term"].astype(int)

    # ---------- INTEREST RATE ----------
    if df["int_rate"].dtype == "object":
        df["int_rate"] = df["int_rate"].str.replace("%", "", regex=False)
        df["int_rate"] = df["int_rate"].astype(float)

    # ---------- REVOL UTIL ----------
    if "revol_util" in df.columns:
        if df["revol_util"].dtype == "object":
            df["revol_util"] = df["revol_util"].str.replace("%", "", regex=False)
            df["revol_util"] = df["revol_util"].astype(float)

    return df

# ==============================
# 4. BUILD PIPELINE + TRAIN
# ==============================
def train_model(df):

    X = df.drop("target", axis=1)
    y = df["target"]

    # identify column types
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(include="object").columns.tolist()

    print("\nNumeric Features:", numeric_features)
    print("\nCategorical Features:", categorical_features)

    # numeric pipeline
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # categorical pipeline
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # combine
    preprocessor = ColumnTransformer([
        ("num", num_pipeline, numeric_features),
        ("cat", cat_pipeline, categorical_features)
    ])

    # full pipeline
    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    # split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining model...")
    model_pipeline.fit(X_train, y_train)

    # evaluation
    preds = model_pipeline.predict(X_test)
    prob = model_pipeline.predict_proba(X_test)[:, 1]

    print("\nClassification Report:\n")
    print(classification_report(y_test, preds))

    print("\nROC AUC:", roc_auc_score(y_test, prob))

    # save pipeline
    joblib.dump(model_pipeline, "loan_model.pkl")
    print("\nModel saved as loan_model.pkl")

    return model_pipeline

def explain_sample(model_pipeline, df):

    print("\nGenerating SHAP explanation for one sample...")

    X = df.drop("target", axis=1)

    # take background sample (VERY IMPORTANT)
    background = X.sample(200, random_state=42)

    # single applicant
    sample = X.iloc[[0]]

    preprocessor = model_pipeline.named_steps["preprocessor"]
    model = model_pipeline.named_steps["model"]

    # transform both
    X_background = preprocessor.transform(background)
    X_sample = preprocessor.transform(sample)

    # SHAP explainer
    explainer = shap.LinearExplainer(model, X_background)

    shap_values = explainer(X_sample)

    print("\nTop feature impacts (first 15):")
    print(shap_values.values[0][:15])

if __name__ == "__main__":

    print("\nLoading dataset...")
    df = load_data(DATA_PATH)

    print("Cleaning target...")
    df = clean_target(df)

    print("Basic cleaning...")
    df = basic_cleaning(df)

    print("Dataset shape after cleaning:", df.shape)

    model_pipeline = train_model(df)
    explain_sample(model_pipeline, df)