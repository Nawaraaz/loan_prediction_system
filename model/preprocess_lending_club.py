import pandas as pd
import numpy as np

DATA_PATH = "../data/lending_club.csv"
OUTPUT_PATH = "../data/lendingclub_cleaned.csv"

# LOAD DATA
def load_data():
    print("\nLoading LendingClub dataset...")
    df = pd.read_csv(DATA_PATH)
    print("Original shape:", df.shape)
    return df

# TARGET CLEANING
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

# BASIC CLEANING
def basic_cleaning(df):

    drop_cols = [
        "emp_title",
        "title",
        "address",
        "loan_status"
    ]
    df = df.drop(columns=drop_cols, errors="ignore")

    # TERM
    df["term"] = df["term"].astype(str).str.strip()
    df["term"] = df["term"].str.replace(" months", "", regex=False)
    df["term"] = df["term"].astype(int)

    # INTEREST RATE
    if df["int_rate"].dtype == "object":
        df["int_rate"] = df["int_rate"].str.replace("%", "", regex=False)
        df["int_rate"] = df["int_rate"].astype(float)

    # REVOL UTIL
    if df["revol_util"].dtype == "object":
        df["revol_util"] = df["revol_util"].str.replace("%", "", regex=False)
        df["revol_util"] = df["revol_util"].astype(float)

    return df


# SAVE CLEANED DATA
def save_cleaned(df):
    print("Cleaned shape:", df.shape)
    df.to_csv(OUTPUT_PATH, index=False)
    print("\nSaved cleaned dataset:", OUTPUT_PATH)


def preprocess_pipeline():

    df = load_data()

    df = clean_target(df)
    df = basic_cleaning(df)

    save_cleaned(df)

    print("\nLendingClub preprocessing complete.")


if __name__ == "__main__":
    preprocess_pipeline()