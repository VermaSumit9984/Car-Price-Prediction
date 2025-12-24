from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
import pandas as pd
import os

def evaluate_model(model, X_test, y_test, save_path=None):
    """
    Evaluate a trained regression model on test data.

    Parameters:
    -----------
    model : trained model object
        The trained regression model (e.g., LinearRegression, RandomForest).
    X_test : pd.DataFrame
        Test feature dataset.
    y_test : pd.Series or np.array
        Actual test target values.
    save_path : str, optional
        If provided, saves the evaluation metrics as a CSV file.

    Returns:
    --------
    dict
        A dictionary containing R², MAE, and RMSE.
    """

    print("⚙️ Evaluating model performance...")

    # Make predictions
    preds = model.predict(X_test)

    # Calculate metrics
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    # Print results neatly
    print("\n📊 Model Evaluation Metrics:")
    print(f"R² Score  : {r2:.3f}")
    print(f"MAE       : {mae:.2f}")
    print(f"RMSE      : {rmse:.2f}")

    # Store results in dictionary
    results = {"R2_Score": r2, "MAE": mae, "RMSE": rmse}

    # Optionally save metrics
    if save_path:
        df = pd.DataFrame([results])
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"\n💾 Evaluation metrics saved to: {save_path}")

    return results
