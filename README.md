# 🚗 Car Price Prediction

A complete end-to-end machine learning project predicting used car prices.

## Project Structure
- data/: raw and processed data
- src/: ML pipeline modules
- saved_models/: trained model and encoders
- app/: Flask web app

## Steps to Run
1. Create virtual env and install `requirements.txt`
2. Place your dataset in `data/raw/car_data.csv`
3. Run pipeline in Python:
   ```python
   from src.data_ingestion import load_raw_data
   from src.data_preprocessing import preprocess_data
   from src.model_training import train_and_save_model
   from src.model_evaluation import evaluate_model

   df = load_raw_data("data/raw/car_data.csv", "data/processed")
   X_train, X_test, y_train, y_test = preprocess_data(df, "saved_models")
   model = train_and_save_model(X_train, y_train, "saved_models/car_price_model.pkl")
   evaluate_model(model, X_test, y_test)
