
import os
import sys
import subprocess

# Add the utils directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), "utils"))

from data_loader import load_and_fuse_data, DATA_PATH_CANDIDATE
from model_training_evaluation import run_ablation_study

def install_package(package):
    try:
        __import__(package)
        print(f"{package} is already installed.")
    except ImportError:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"{package} installed successfully.")

# Ensure required packages are installed
# install_package("glucose360") # This might take time, let's assume it's pre-installed or will be installed by the environment
# install_package("xgboost") # Same for xgboost

# The environment should ensure these are available. 
# If not, the import in data_loader or model_training_evaluation will fail, 
# and the error will be propagated as per instructions for Glucose360.

def main():
    print("\n=======================================================")
    print("Starting AI-READI Multimodal Diabetes Classification")
    print("=======================================================\n")

    # 1. Load and fuse data from all modalities
    X, y, person_ids, insulin_dependent_status = load_and_fuse_data(base_data_path=DATA_PATH_CANDIDATE)

    print("\nData loading and fusion complete. Starting model training and evaluation.")

    # 2. Run ablation study and classify
    run_ablation_study(X, y, person_ids, insulin_dependent_status)

    print("\n=======================================================")
    print("AI-READI Multimodal Diabetes Classification Complete")
    print("Results saved to /workplace/project/classification_results.json")
    print("=======================================================\n")

if __name__ == "__main__":
    main()
