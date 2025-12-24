# src/prediction.py

import joblib
import numpy as np
import pandas as pd
import os

# ===========================
# File Paths
# ===========================
MODEL_PATH = os.path.join("saved_models", "car_price_model.pkl")
ENCODER_PATH = os.path.join("saved_models", "transformers", "encoder.joblib")
SCALER_PATH = os.path.join("saved_models", "transformers", "scaler.joblib")

# ===========================
# Load Model & Transformers
# ===========================
try:
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception as e:
    raise Exception(f"Error loading model or transformers: {e}")

# ===========================
# Prediction Function
# ===========================
def predict_price(input_data: dict) -> float:
    """
    Takes a dictionary of car features and returns the predicted price.
    
    Example:
    input_data = {
        'brand': 'Toyota',
        'model': 'Corolla',
        'model_year': 2018,
        'mileage': 45000,
        'fuel_type': 'Petrol',
        'engine': 1500,
        'transmission': 'Automatic',
        'ext_color': 'White',
        'int_color': 'Black',
        'accident': 0,
        'clean_title': 1
    }
    """

    # Convert to DataFrame
    df = pd.DataFrame([input_data])

    # Identify columns
    categorical_cols = ['brand', 'model', 'fuel_type', 'transmission', 'ext_color', 'int_color']
    numeric_cols = ['model_year', 'mileage', 'engine', 'accident', 'clean_title']

    # ===========================
    # Encoding Categorical Columns
    # ===========================
    try:
        encoded_array = encoder.transform(df[categorical_cols])
        encoded_df = pd.DataFrame(encoded_array, columns=encoder.get_feature_names_out(categorical_cols))
    except Exception as e:
        raise ValueError(f"Error encoding data: {e}")

    # ===========================
    # Scaling Numeric Columns
    # ===========================
    try:
        scaled_array = scaler.transform(df[numeric_cols])
        scaled_df = pd.DataFrame(scaled_array, columns=numeric_cols)
    except Exception as e:
        raise ValueError(f"Error scaling numeric data: {e}")

    # Combine encoded and scaled features
    X_input = pd.concat([encoded_df, scaled_df], axis=1)

    # ===========================
    # Make Prediction
    # ===========================
    try:
        predicted_price = model.predict(X_input)[0]
    except Exception as e:
        raise ValueError(f"Error during prediction: {e}")

    return round(float(predicted_price), 2)


# ===========================
# For Local Testing
# ===========================
if __name__ == "__main__":
    sample_input = {
        'brand': 'Toyota',
        'model': 'Corolla',
        'model_year': 2018,
        'mileage': 45000,
        'fuel_type': 'Petrol',
        'engine': 1500,
        'transmission': 'Automatic',
        'ext_color': 'White',
        'int_color': 'Black',
        'accident': 0,
        'clean_title': 1
    }

    price = predict_price(sample_input)
    print(f"Predicted Car Price: ₹{price}")
