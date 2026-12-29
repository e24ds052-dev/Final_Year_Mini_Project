import pandas as pd


def preprocess_data(data):
    """
    Perform initial data preprocessing.
    """

    # Create a copy to preserve the original dataset
    data = data.copy()

    # Convert incident_open_date to datetime
    data["incident_open_date"] = pd.to_datetime(
        data["incident_open_date"]
    )

    # Check for missing values
    if data.isnull().sum().sum() > 0:
        raise ValueError("Dataset contains missing values.")

    # Check for duplicate records
    if data.duplicated().sum() > 0:
        raise ValueError("Dataset contains duplicate records.")

    print("Data preprocessing completed successfully!")
    print("Dataset shape:", data.shape)

    return data
