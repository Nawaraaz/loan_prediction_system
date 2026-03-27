import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier


DATA_PATH = "../data/german_credit_cleaned.csv"


# ==============================
# LOAD CLEAN DATA
# ==============================
def load_data():
    print("\nLoading cleaned German Credit dataset...")
    df = pd.read_csv(DATA_PATH)
    print("Shape:", df.shape)
    return df


# ==============================
# BUILD PIPELINE
# ==============================
def build_pipeline(X):

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "string"]).columns.tolist()

    print("\nNumeric Features:", numeric_features)
    print("\nCategorical Features:", categorical_features)

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipeline, numeric_features),
        ("cat", cat_pipeline, categorical_features)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            class_weight="balanced",
            random_state=42
        ))
    ])

    return pipeline


# ==============================
# TRAIN MODEL
# ==============================
def train():

    df = load_data()

    y = df["target"]
    X = df.drop("target", axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    pipeline = build_pipeline(X)

    print("\nTraining Random Forest on German Credit...")
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    prob = pipeline.predict_proba(X_test)[:, 1]

    print("\nClassification Report:\n")
    print(classification_report(y_test, preds))

    print("\nROC AUC:", roc_auc_score(y_test, prob))

    joblib.dump(pipeline, "german_credit_model.pkl")
    print("\nModel saved as german_credit_model.pkl")


if __name__ == "__main__":
    train()