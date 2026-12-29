# ============================================
# DATA LOADER
# Project: AI for Early Detection of High-Impact
# IT Incidents in Retail
# ============================================

import pandas as pd
from pathlib import Path


def load_data(file_path):
    """
    Load the raw IT incident dataset.

    Parameters:
        file_path (str): Path to the CSV dataset.

    Returns:
        pd.DataFrame: Loaded dataset.
    """

    file_path = Path(file_path)

    # Check whether the dataset exists
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # Load dataset
    data = pd.read_csv(file_path)

    # Check whether dataset is empty
    if data.empty:
        raise ValueError("The dataset is empty.")

    print("Dataset loaded successfully!")
    print("Dataset shape:", data.shape)

    return data