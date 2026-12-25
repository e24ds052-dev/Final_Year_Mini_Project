import joblib
import os

# Main project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Central storage directory
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

os.makedirs(ARTIFACT_DIR, exist_ok=True)


# Function to save variables
def save_data(data, filename):

    path = os.path.join(ARTIFACT_DIR, filename)

    joblib.dump(data, path)

    print(f"Data saved successfully: {filename}")


# Function to load variables
def load_data(filename):

    path = os.path.join(ARTIFACT_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    return joblib.load(path)


print("Central data storage system initialized!")