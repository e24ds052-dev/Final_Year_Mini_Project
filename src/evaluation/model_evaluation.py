from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(model, X_test, y_test, threshold=0.5):

    """
    Evaluate the trained model using test data.
    """

    # Predict probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Apply decision threshold
    y_pred = (y_prob >= threshold).astype(int)

    # Calculate evaluation metrics
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "F2 Score": fbeta_score(
            y_test, y_pred, beta=2, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob)
    }

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("\n===== MODEL EVALUATION RESULTS =====")

    print(f"\nDecision Threshold: {threshold}")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["No SLA Breach", "SLA Breach"],
            zero_division=0
        )
    )

    return {
        "metrics": metrics,
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "y_prob": y_prob
    }