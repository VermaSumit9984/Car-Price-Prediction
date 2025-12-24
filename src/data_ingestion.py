# src/data_ingestion.py

import pandas as pd
import os

def load_raw_data(input_path: str, output_path: str) -> pd.DataFrame:
    """
    Loads the raw CSV dataset and saves a copy into the processed folder.

    Parameters:
        input_path (str): Path to the raw dataset (e.g., data/raw/car_data.csv)
        output_path (str): Directory where processed data will be stored (e.g., data/processed)

    Returns:
        pd.DataFrame: Loaded dataset
    """

    # Ensure output folder exists
    if not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)

    try:
        # Load raw dataset
        df = pd.read_csv(input_path)
        print(f"✅ Successfully loaded data from: {input_path}")
        print(f"📊 Dataset Shape: {df.shape}")
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ Input file not found at {input_path}")
    except Exception as e:
        raise Exception(f"⚠️ Error loading raw data: {e}")

    # Save ingested copy
    try:
        output_file = os.path.join(output_path, "car_data_ingested.csv")
        df.to_csv(output_file, index=False)
        print(f"💾 Ingested data saved to: {output_file}")
    except Exception as e:
        raise Exception(f"⚠️ Error saving ingested data: {e}")

    return df


# =========================================
# For Local Testing
# =========================================
if __name__ == "__main__":
    RAW_PATH = "data/raw/car_data.csv"
    PROCESSED_PATH = "data/processed"
    df = load_raw_data(RAW_PATH, PROCESSED_PATH)
    print(df.head())
