from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import os

# Initialize Flask app
app = Flask(__name__)

# Paths for saved models and transformers
MODEL_PATH = os.path.join("saved_models", "car_price_model.pkl")
ENCODER_PATH = os.path.join("saved_models", "transformers", "encoder.joblib")
SCALER_PATH = os.path.join("saved_models", "transformers", "scaler.joblib")

# Load model and preprocessing objects
model = joblib.load(MODEL_PATH)
encoders = joblib.load(ENCODER_PATH)
scaler = joblib.load(SCALER_PATH)

@app.route("/")
def index():
    """Render the input form page."""
    return render_template("index.html", prediction_text=None)

@app.route("/predict", methods=["POST"])
def predict():
    """Handle user input and return predicted car price."""
    try:
        # Convert form data to DataFrame
        data = {key: [value] for key, value in request.form.items()}
        df = pd.DataFrame(data)

        # Convert numeric fields safely
        numeric_cols = ["mileage", "engine", "model_year"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Handle missing or invalid values
        if df[numeric_cols].isnull().any().any():
            return render_template("index.html", prediction_text="⚠ Please enter valid numeric values.")

        # Encode categorical features using saved LabelEncoders
        for col, le in encoders.items():
            if col in df.columns:
                # Handle unseen categories gracefully
                df[col] = df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                df[col] = le.transform(df[col].astype(str))

        # Scale numeric columns
        df[numeric_cols] = scaler.transform(df[numeric_cols])

        # Predict
        predicted_price = model.predict(df)[0]
        predicted_price = np.round(predicted_price, 2)

        return render_template(
            "index.html",
            prediction_text=f"💰 Predicted Car Price: ₹{predicted_price:,.2f}"
        )

    except Exception as e:
        print(f"❌ Error: {e}")
        return render_template("index.html", prediction_text="❌ An error occurred during prediction.")

if __name__ == "__main__":
    app.run(debug=True)
