import joblib
from pathlib import Path


# Define model storage location
MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "final_logistic_regression.joblib"
)


def save_model(model, threshold=0.5):

    """
    Save the complete trained ML pipeline.
    """

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model_artifact = {
        "model": model,
        "threshold": threshold,
        "model_name": "Class-Weighted Logistic Regression"
    }

    joblib.dump(model_artifact, MODEL_PATH)

    print("\nModel saved successfully!")
    print("Location:", MODEL_PATH)

    return MODEL_PATH


def load_model():

    """
    Load the previously saved ML pipeline.
    """

    model_artifact = joblib.load(MODEL_PATH)

    print("\nModel loaded successfully!")

    return model_artifact