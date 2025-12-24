# import os
# import pandas as pd
# import joblib
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
# import numpy as np

# def train_model(data_path="data/processed/car_data_cleaned.csv", model_dir="saved_models"):
#     # Load cleaned data
#     df = pd.read_csv(data_path)

#     # Separate features and target
#     if 'price' not in df.columns:
#         raise ValueError("❌ 'price' column not found in the dataset!")
#     X = df.drop("price", axis=1)
#     y = df["price"]

#     # Load encoder and scaler (✅ FIX: use correct filenames)
#     encoder_path = os.path.join(model_dir, "transformers", "encoder.joblib")
#     scaler_path = os.path.join(model_dir, "transformers", "scaler.joblib")

#     if not os.path.exists(encoder_path) or not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"❌ Encoder or Scaler not found in {model_dir}/transformers!\n"
#                                 f"Expected files:\n - {encoder_path}\n - {scaler_path}")

#     encoder = joblib.load(encoder_path)
#     scaler = joblib.load(scaler_path)

#     # Identify categorical and numeric columns
#     categorical_cols = encoder.feature_names_in_
#     numeric_cols = scaler.feature_names_in_

#     # Apply encoding and scaling
#     encoded = encoder.transform(X[categorical_cols])
#     encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(categorical_cols))

#     scaled = scaler.transform(X[numeric_cols])
#     scaled_df = pd.DataFrame(scaled, columns=numeric_cols)

#     # Merge both
#     X_transformed = pd.concat([encoded_df, scaled_df], axis=1)

#     # Train-test split
#     X_train, X_test, y_train, y_test = train_test_split(X_transformed, y, test_size=0.2, random_state=42)

#     # Train RandomForest model
#     print("🚀 Training RandomForest model...")
#     model = RandomForestRegressor(n_estimators=150, random_state=42)
#     model.fit(X_train, y_train)

#     # Evaluate
#     preds = model.predict(X_test)
#     r2 = r2_score(y_test, preds)
#     mae = mean_absolute_error(y_test, preds)
#     rmse = np.sqrt(mean_squared_error(y_test, preds))

#     print(f"✅ Model trained successfully!")
#     print(f"📊 R2 Score: {r2:.3f}")
#     print(f"📉 MAE: {mae:.2f}, RMSE: {rmse:.2f}")

#     # Save model
#     os.makedirs(model_dir, exist_ok=True)
#     model_path = os.path.join(model_dir, "car_price_model.joblib")
#     joblib.dump(model, model_path)
#     print(f"💾 Model saved to: {model_path}")

# if __name__ == "__main__":
#     train_model()

import os
import pandas as pd
import joblib
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def load_data():
    data_path = os.path.join("data", "processed", "car_data_cleaned.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"❌ Cleaned data not found at: {data_path}")
    print(f"✅ Loaded cleaned data from: {data_path}")
    return pd.read_csv(data_path)


def train_model():
    df = load_data()

    target_col = "price"

    # ✅ Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # ✅ Automatically detect categorical columns (string/object dtype)
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    print(f"📋 Detected categorical columns: {categorical_cols}")

    # Convert categorical columns to string (CatBoost requirement)
    for col in categorical_cols:
        X[col] = X[col].astype(str)

    # ✅ Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ✅ Define CatBoost model
    model = CatBoostRegressor(
        iterations=800,
        learning_rate=0.05,
        depth=8,
        loss_function='RMSE',
        eval_metric='R2',
        cat_features=categorical_cols,
        verbose=100
    )

    print("🚀 Training CatBoost model...")
    model.fit(
        X_train, y_train,
        eval_set=(X_test, y_test),
        use_best_model=True
    )

    # ✅ Evaluate model
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred, squared=False)

    print(f"\n✅ Model trained successfully!")
    print(f"📊 R2 Score: {r2:.3f}")
    print(f"📉 MAE: {mae:.2f}, RMSE: {rmse:.2f}")

    # ✅ Save model
    os.makedirs("saved_models", exist_ok=True)
    model_path = os.path.join("saved_models", "catboost_car_price_model.joblib")
    joblib.dump(model, model_path)
    print(f"💾 Model saved to: {model_path}")


if __name__ == "__main__":
    train_model()
