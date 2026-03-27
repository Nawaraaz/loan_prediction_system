import pandas as pd
import numpy as np


DATA_PATH = "../data/german_credit_data.csv"
OUTPUT_PATH = "../data/german_credit_cleaned.csv"


# LOAD DATA

def load_data():
    print("\nLoading German Credit dataset...")
    df = pd.read_csv(DATA_PATH)
    print("Shape:", df.shape)
    return df


# BASIC CLEANING
def basic_cleaning(df):
    # remove extra spaces in column names
    df.columns = df.columns.str.strip()

    # ensure target is numeric
    # some versions use 1/2 instead of 0/1
    if df["target"].dtype == "object":
        df["target"] = df["target"].astype(int)

    # convert boolean-like columns if needed
    # example: telephone, is_foreign_worker
    for col in ["telephone", "is_foreign_worker"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    return df


# ==============================
# CHECK MISSING VALUES
# ==============================
def check_missing(df):

    missing = df.isnull().sum()
    print("\nMissing values per column:\n")
    print(missing[missing > 0])


# ==============================
# SAVE CLEAN DATASET
# ==============================
def save_cleaned(df):

    df.to_csv(OUTPUT_PATH, index=False)
    print("\nCleaned dataset saved to:", OUTPUT_PATH)


# ==============================
# MAIN PIPELINE
# ==============================
def preprocess_pipeline():

    df = load_data()

    df = basic_cleaning(df)

    check_missing(df)

    save_cleaned(df)

    print("\nPreprocessing complete.")


if __name__ == "__main__":
    preprocess_pipeline()