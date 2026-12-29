import importlib
from pathlib import Path


# Dataset path
DATASET_PATH = Path(
    r"C:\Users\acer\Downloads\Fashion_IT.csv"
)


def main():

    print("\n===== MACHINE LEARNING PIPELINE STARTED =====")

    # Import modules
    data_loader = importlib.import_module(
        "src.data.data_loader"
    )

    preprocessing = importlib.import_module(
        "src.data.data_preprocessing"
    )

    feature_engineering = importlib.import_module(
        "src.features.feature_engineering"
    )

    model_training = importlib.import_module(
        "src.models.model_training"
    )

    model_evaluation = importlib.import_module(
        "src.evaluation.model_evaluation"
    )

    model_pipeline = importlib.import_module(
        "src.models.model_pipeline"
    )

    # STEP 1: Load Dataset
    print("\nSTEP 1: Loading Dataset")

    data = data_loader.load_data(str(DATASET_PATH))

    # STEP 2: Data Preprocessing
    print("\nSTEP 2: Data Preprocessing")

    processed_data = preprocessing.preprocess_data(data)

    # STEP 3: Feature Engineering
    print("\nSTEP 3: Feature Engineering")

    X, y, dates = feature_engineering.prepare_features(
        processed_data
    )

    # STEP 4: Chronological Train-Test Split
    print("\nSTEP 4: Chronological Train-Test Split")

    (
        X_train, X_test,
        y_train, y_test,
        dates_train, dates_test
    ) = model_training.chronological_train_test_split(
        X, y, dates
    )

    # STEP 5: Final Model Training
    print("\nSTEP 5: Final Model Training")

    final_model = model_training.train_final_model(
        X_train,
        y_train
    )

    # STEP 6: Model Evaluation
    print("\nSTEP 6: Model Evaluation")

    evaluation_results = model_evaluation.evaluate_model(
        final_model,
        X_test,
        y_test,
        threshold=0.5
    )

    # STEP 7: Save Final Model
    print("\nSTEP 7: Saving Final Model")

    model_path = model_pipeline.save_model(
        final_model,
        threshold=0.5
    )

    # STEP 8: Verify Saved Model
    print("\nSTEP 8: Loading Saved Model")

    loaded_artifact = model_pipeline.load_model()

    loaded_model = loaded_artifact["model"]
    loaded_threshold = loaded_artifact["threshold"]

    print("Loaded Model:", loaded_artifact["model_name"])
    print("Loaded Threshold:", loaded_threshold)

    # Verify predictions
    loaded_predictions = (
        loaded_model.predict_proba(X_test)[:, 1]
        >= loaded_threshold
    ).astype(int)

    predictions_match = (
        loaded_predictions == evaluation_results["y_pred"]
    ).all()

    print("\nPredictions Match:", predictions_match)

    # PIPELINE SUMMARY
    print("\n===== PIPELINE SUMMARY =====")

    print("Original Dataset:", data.shape)
    print("Processed Dataset:", processed_data.shape)

    print("Training Features:", X_train.shape)
    print("Testing Features:", X_test.shape)

    print("Training Target:", y_train.shape)
    print("Testing Target:", y_test.shape)

    print("Final Model:", final_model)
    print("Saved Model Location:", model_path)

    print("\n===== PIPELINE COMPLETED SUCCESSFULLY =====")

    return (
        X_train, X_test,
        y_train, y_test,
        dates_train, dates_test,
        final_model,
        evaluation_results,
        loaded_artifact
    )


if __name__ == "__main__":
    main()