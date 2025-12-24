import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import os

def select_important_features(X, y, n=8, save_path=None):
    """
    Select top-n important features using RandomForestRegressor feature importance.

    Parameters:
    -----------
    X : pd.DataFrame
        Input features dataframe.
    y : pd.Series or np.array
        Target variable (car prices).
    n : int, optional (default=8)
        Number of top features to select.
    save_path : str, optional
        If provided, saves the top features and importance scores to a CSV file.

    Returns:
    --------
    pd.Series
        A pandas Series of the top n important features with their importance scores.
    """

    print("🚀 Running Feature Importance Selection using RandomForest...")

    # Initialize and fit RandomForest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)

    # Calculate feature importances
    importances = pd.Series(rf.feature_importances_, index=X.columns)

    # Sort and select top-n
    important_features = importances.sort_values(ascending=False).head(n)

    # Display results neatly
    print("\n🔍 Top Important Features:")
    for feature, importance in important_features.items():
        print(f"{feature:<25}: {importance:.4f}")

    # Save selected features if requested
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        important_features.to_csv(save_path, header=["Importance"])
        print(f"\n💾 Important features saved to: {save_path}")

    return important_features
