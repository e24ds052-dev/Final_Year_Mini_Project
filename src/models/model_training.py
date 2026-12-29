import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.features.feature_engineering import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES
)

def chronological_train_test_split(X, y, dates):
    """
    Chronological split:
    Training: 2022–2024
    Testing: 2025
    """

    # Validate indexes
    if not (X.index.equals(y.index) and X.index.equals(dates.index)):
        raise ValueError("X, y and dates must have matching indexes.")

    dates = pd.to_datetime(dates)

    # Sort records chronologically
    sorted_indices = dates.sort_values(kind="stable").index

    X = X.loc[sorted_indices]
    y = y.loc[sorted_indices]
    dates = dates.loc[sorted_indices]

    # Define chronological split
    train_mask = dates < "2025-01-01"
    test_mask = dates.dt.year == 2025

    # Validate date range
    if not (train_mask | test_mask).all():
        raise ValueError("Some records fall outside the expected date range.")

    # Split features
    X_train = X.loc[train_mask].reset_index(drop=True)
    X_test = X.loc[test_mask].reset_index(drop=True)

    # Split target
    y_train = y.loc[train_mask].reset_index(drop=True)
    y_test = y.loc[test_mask].reset_index(drop=True)

    # Split dates
    dates_train = dates.loc[train_mask].reset_index(drop=True)
    dates_test = dates.loc[test_mask].reset_index(drop=True)

    print("Chronological splitting completed!")

    print("\nTraining Shape:", X_train.shape)
    print("Testing Shape:", X_test.shape)

    print("\nTraining Period:")
    print(dates_train.min(), "to", dates_train.max())

    print("\nTesting Period:")
    print(dates_test.min(), "to", dates_test.max())

    return (
        X_train, X_test,
        y_train, y_test,
        dates_train, dates_test
    )

def train_final_model(X_train, y_train):
    """
    Train the final class-weighted Logistic Regression model.
    """

    # Validate input features
    required_features = (
        CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    )

    missing_features = [
        col for col in required_features
        if col not in X_train.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    if len(X_train) != len(y_train):
        raise ValueError("Training features and target sizes do not match.")

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            ),
            (
                "num",
                StandardScaler(),
                NUMERICAL_FEATURES
            )
        ]
    )

    # Final Logistic Regression model
    classifier = LogisticRegression(
        C=0.01,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    )

    # Complete ML pipeline
    final_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    # Train using training data only
    final_model.fit(
        X_train[required_features],
        y_train
    )

    print("\nFinal Logistic Regression Model Trained Successfully!")

    print("Training Records:", len(X_train))
    print("Original Features:", len(required_features))

    print("Model:", classifier)
    
    return final_model