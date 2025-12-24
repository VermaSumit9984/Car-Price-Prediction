# =====================================
# File: src/data_preprocessing.py
# =====================================

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

def preprocess_data(input_df: pd.DataFrame, output_path: str):
    """
    Clean, encode, and scale data. 
    Saves cleaned dataset, encoder, and scaler for future prediction use.
    """

    df = input_df.copy()
    print("🔹 Starting preprocessing...")

    # ==========================================================
    # (1) Normalize Column Names
    # ==========================================================
    df.columns = df.columns.str.strip().str.lower()

    # ==========================================================
    # (2) Handle Missing / Invalid Values
    # ==========================================================
    df.replace(["?", "", "NA", "na", "--"], np.nan, inplace=True)

    # ✅ Clean "price" column — remove "$" and "," then convert to float
    if "price" in df.columns:
        df["price"] = df["price"].astype(str).str.replace("[$,]", "", regex=True)
        df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # ✅ Clean "milage" column — keep only numbers and decimal points
    if "milage" in df.columns:
        df["milage"] = df["milage"].astype(str).str.replace("[^0-9.]", "", regex=True)
        df["milage"] = pd.to_numeric(df["milage"], errors="coerce")

    # ✅ Clean "engine" column — remove 'cc' or 'L' etc., keep only numbers
    if "engine" in df.columns:
        df["engine"] = df["engine"].astype(str).str.replace("[^0-9.]", "", regex=True)
        df["engine"] = pd.to_numeric(df["engine"], errors="coerce")

    # ==========================================================
    # (3) Convert 'accident' and 'clean_title' columns to numeric
    # ==========================================================
    if "accident" in df.columns:
        df["accident"] = df["accident"].astype(str).str.lower().map({
            "no accidents reported": 0,
            "at least 1 accident or damage reported": 1,
            "none reported": 0,
            "1 accident reported": 1,
        }).fillna(0)

    if "clean_title" in df.columns:
        df["clean_title"] = df["clean_title"].astype(str).str.lower().map({
            "yes": 1,
            "no": 0,
            "clean": 1,
            "rebuilt": 0
        }).fillna(0)

    # ==========================================================
    # (4) Fill Missing Numeric Values with Median
    # ==========================================================
    for col in ["price", "milage", "engine", "model_year"]:
        if col in df.columns:
            if df[col].notnull().any():
                median_value = df[col].median()
                df[col] = df[col].fillna(median_value)
            else:
                df[col] = 0

    print(f"✅ Data after cleaning: {df.shape}")
    if df.empty:
        raise ValueError("❌ All rows were dropped during cleaning! Check your data.")

    # ==========================================================
    # (5) Feature Selection
    # ==========================================================
    expected_cols = [
        "brand", "model", "model_year", "milage", "fuel_type", "engine",
        "transmission", "ext_col", "int_col", "accident", "clean_title", "price"
    ]
    df = df[[col for col in expected_cols if col in df.columns]]

    # ==========================================================
    # (6) Split Features & Target
    # ==========================================================
    X = df.drop("price", axis=1)
    y = df["price"]

    # ==========================================================
    # (7) Encode Categorical Columns
    # ==========================================================
    categorical_cols = [col for col in ["brand", "model", "fuel_type", "transmission", "ext_col", "int_col"] if col in X.columns]

    if categorical_cols:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoded_array = encoder.fit_transform(X[categorical_cols])
        encoded_df = pd.DataFrame(encoded_array, columns=encoder.get_feature_names_out(categorical_cols))
        X_encoded = pd.concat([X.drop(columns=categorical_cols).reset_index(drop=True),
                               encoded_df.reset_index(drop=True)], axis=1)
    else:
        print("⚠️ No categorical columns found to encode.")
        X_encoded = X.copy()
        encoder = None

    # ==========================================================
    # (8) Scale Numeric Columns
    # ==========================================================
    numeric_cols = [col for col in ["model_year", "milage", "engine", "accident", "clean_title"] if col in X_encoded.columns]
    scaler = StandardScaler()
    X_encoded[numeric_cols] = scaler.fit_transform(X_encoded[numeric_cols])

    # ==========================================================
    # (9) Save Transformers
    # ==========================================================
    transformers_dir = os.path.join(output_path, "transformers")
    os.makedirs(transformers_dir, exist_ok=True)

    if encoder:
        joblib.dump(encoder, os.path.join(transformers_dir, "encoder.joblib"))
    joblib.dump(scaler, os.path.join(transformers_dir, "scaler.joblib"))
    print("💾 Saved encoder and scaler in:", transformers_dir)

    # ==========================================================
    # (10) Save Cleaned Dataset
    # ==========================================================
    cleaned_path = os.path.join("data", "processed", "car_data_cleaned.csv")
    df.to_csv(cleaned_path, index=False)
    print("💾 Cleaned dataset saved to:", cleaned_path)

    # ==========================================================
    # (11) Train-Test Split
    # ==========================================================
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    print("✅ Data preprocessing complete!")
    print(f"📊 Training shape: {X_train.shape}, Test shape: {X_test.shape}")

    return X_train, X_test, y_train, y_test


# ==========================================================
# (12) For Local Testing
# ==========================================================
if __name__ == "__main__":
    from src.data_ingestion import load_raw_data

    RAW_PATH = "data/raw/car_data.csv"
    PROCESSED_PATH = "data/processed"

    df = load_raw_data(RAW_PATH, PROCESSED_PATH)
    X_train, X_test, y_train, y_test = preprocess_data(df, "saved_models")
