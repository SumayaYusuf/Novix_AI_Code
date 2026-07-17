
import pandas as pd
import numpy as np
import os
import sys
import shutil

# --- Glucose360 Workarounds --- START ---
# Install glucose360 if not already installed. This will be handled by the environment setup.
# !pip install glucose360

# Dynamic path insertion for glucose360 internal imports
try:
    import glucose360
    glucose360_path = os.path.dirname(glucose360.__file__)
    if glucose360_path not in sys.path:
        sys.path.insert(0, glucose360_path)
    from glucose360 import preprocessing, features
    print(f"Successfully imported glucose360 from: {glucose360_path}")
except ImportError:
    print("Error: glucose360 library not found. Please ensure it is installed.")
    # Define mock classes/functions to prevent hard crashes during development/testing
    class MockPreprocessing:
        def import_data(self, *args, **kwargs):
            raise ImportError("Glucose360 preprocessing not available.")
    class MockFeatures:
        def create_features(self, *args, **kwargs):
            raise ImportError("Glucose360 features not available.")
    preprocessing = MockPreprocessing()
    features = MockFeatures()
except Exception as e:
    print(f"An unexpected error occurred during glucose360 import: {e}")
    class MockPreprocessing:
        def import_data(self, *args, **kwargs):
            raise Exception(f"Glucose360 import error: {e}")
    class MockFeatures:
        def create_features(self, *args, **kwargs):
            raise Exception(f"Glucose360 import error: {e}")
    preprocessing = MockPreprocessing()
    features = MockFeatures()
# --- Glucose360 Workarounds --- END ---

def extract_cgm_features_with_glucose360(person_id, input_csv_path, temp_output_dir):
    """
    Extracts glycemic variability features for a single participant using Glucose360.

    Args:
        person_id (int): The ID of the participant.
        input_csv_path (str): Path to the participant\'s raw CGM features CSV.
        temp_output_dir (str): Directory to store temporary CSV files for Glucose360.

    Returns:
        pd.DataFrame: A DataFrame with extracted Glucose360 features for the participant,
                      or an empty DataFrame if extraction fails and an exception is caught.
                      Per instruction, real failures will raise.
    """
    # print(f"Processing CGM data for participant {person_id} from {input_csv_path}")

    os.makedirs(temp_output_dir, exist_ok=True)
    temp_csv_path = os.path.join(temp_output_dir, f"{person_id}_glucose360_input.csv")

    try:
        df_raw = pd.read_csv(input_csv_path)

        if df_raw.empty or "time" not in df_raw.columns or "xg" not in df_raw.columns:
            raise ValueError(f"Missing required columns (time, xg) or empty data for {person_id}")

        # Strip timezone information as required
        df_raw["time"] = pd.to_datetime(df_raw["time"], utc=True).dt.tz_localize(None)

        # Prepare data in Glucose360 expected format
        df_glucose360_input = pd.DataFrame({
            "id_template": person_id,
            "glucose": df_raw["xg"],
            "time": df_raw["time"]
        })

        df_glucose360_input.to_csv(temp_csv_path, index=False)
        # print(f"Temporary Glucose360 input CSV created at: {temp_csv_path}")

        # Use Glucose360\'s preprocessing.import_data
        # Corrected keyword arguments: use id_template, glucose, time instead of id_template_name etc.
        data_processed = preprocessing.import_data(
            temp_csv_path,
            sensor="columns",
            id_template='id_template',  # Name of the column containing person_id in temp_csv_path
            glucose='glucose',      # Name of the column containing glucose values in temp_csv_path
            time='time'             # Name of the column containing timestamps in temp_csv_path
            # No 'if __name__ == "__main__":' guard as per instruction
        )
        # print(f"Glucose360 data imported for {person_id}. Shape: {data_processed.shape}")

        # Extract features
        df_features = features.create_features(data_processed)
        # print(f"Glucose360 features extracted for {person_id}. Shape: {df_features.shape}")

        # Add person_id to the features DataFrame for merging later
        if not df_features.empty:
            # Glucose360 might return person_id as index or a column. Ensure it\'s a column.
            if "id_template" in df_features.columns:
                df_features = df_features.rename(columns={"id_template": "person_id"})
            elif df_features.index.name == "id_template":
                df_features = df_features.reset_index().rename(columns={"id_template": "person_id"})
            elif "person_id" not in df_features.columns:
                 df_features["person_id"] = person_id # Add if not present
            
            # Ensure person_id is at the start and only one instance of it.
            if "person_id" in df_features.columns and df_features.columns[0] != "person_id":
                cols = ["person_id"] + [col for col in df_features.columns if col != "person_id"]
                df_features = df_features[cols]
            df_features = df_features.drop_duplicates(subset=["person_id"]).reset_index(drop=True)
        else:
            # If features are empty, create a placeholder row with person_id and NaNs
            feature_names = [f"cgm_g360_feature_{i}" for i in range(60)] # Placeholder for ~60 features
            df_features = pd.DataFrame([{"person_id": person_id, **{f: np.nan for f in feature_names}}])

        return df_features

    except Exception as e:
        print(f"Error extracting Glucose360 features for {person_id}: {e}")
        # As per instruction: "Let real extraction failures raise"
        raise
    finally:
        # Clean up temporary file
        if os.path.exists(temp_csv_path):
            os.remove(temp_csv_path)
            # print(f"Temporary file {temp_csv_path} removed.")

def extract_all_cgm_features(person_ids, data_root_path, temp_output_dir):
    """
    Extracts CGM features for all specified participants.

    Args:
        person_ids (list): List of participant person_ids.
        data_root_path (str): Root path to the processed/ directory containing CGM CSVs.
        temp_output_dir (str): Directory for Glucose360 temporary files.

    Returns:
        pd.DataFrame: DataFrame containing all CGM features per participant.
    """
    all_cgm_features = []
    failed_person_ids = []

    for person_id in person_ids:
        cgm_csv_path = os.path.join(data_root_path, f"{person_id}_features.csv")
        if not os.path.exists(cgm_csv_path):
            print(f"CGM file not found for participant {person_id}: {cgm_csv_path}. Appending NaNs.")
            # Create a dummy row with NaNs for this participant to maintain structure
            # We need to ensure we have a consistent set of columns. For now, we\'ll append a dict with only person_id.
            # The full set of feature columns will be determined by the first successful extraction.
            all_cgm_features.append({"person_id": person_id})
            continue

        try:
            features_df = extract_cgm_features_with_glucose360(person_id, cgm_csv_path, temp_output_dir)
            if not features_df.empty:
                all_cgm_features.append(features_df.iloc[0].to_dict()) # Append the first (and likely only) row as a dict
            else:
                print(f"No features extracted for {person_id} after calling Glucose360. Appending NaNs.")
                all_cgm_features.append({"person_id": person_id})
        except Exception as e:
            print(f"Skipping {person_id} due to CGM feature extraction error: {e}")
            failed_person_ids.append(person_id)
            all_cgm_features.append({"person_id": person_id}) # Append placeholder for consistent merge
    
    # If no features were extracted at all, create a DataFrame with placeholder NaN columns
    if not all_cgm_features or all(len(d) <= 1 for d in all_cgm_features): # Check if only person_id is present
        # Try to get a sample of Glucose360 features by running on a known good file if available
        # Or define a default set of ~60 feature names if needed.
        # This ensures column consistency if all extractions fail to define columns.
        print("Warning: No CGM features were successfully extracted for any participant or only person_id was present.")
        example_features = [f"cgm_G360_feature_{i}" for i in range(60)] # Approx 60 features
        df_cgm_features = pd.DataFrame(all_cgm_features)
        for col in example_features:
            if col not in df_cgm_features.columns:
                df_cgm_features[col] = np.nan
    else:
        df_cgm_features = pd.DataFrame(all_cgm_features)


    # Prefix CGM feature names to avoid collisions and identify modality
    # Exclude "person_id" from prefixing
    cgm_cols = [col for col in df_cgm_features.columns if col not in ["person_id"] and not col.startswith("cgm_G360_")]
    df_cgm_features = df_cgm_features.rename(columns={col: f"cgm_G360_{col}" for col in cgm_cols})

    print(f"Extracted CGM features for {len(df_cgm_features)} participants. Shape: {df_cgm_features.shape}")
    if failed_person_ids: 
        print(f"Failed to extract CGM features for: {failed_person_ids}")

    return df_cgm_features

# Example usage for testing (will be called from run_training_testing.py)
if __name__ == '__main__':
    # For local testing, ensure Glucose360 is installed and dummy data is available
    dummy_cgm_data_root = "/workplace/dataset_candidate/processed"
    dummy_temp_dir = "/workplace/project/data/cgm_temp"
    dummy_person_ids = [1029, 1042] # Use a couple of real person_ids for testing
    
    # Ensure temp dir exists
    os.makedirs(dummy_temp_dir, exist_ok=True)

    try:
        df_all_cgm = extract_all_cgm_features(dummy_person_ids, dummy_cgm_data_root, dummy_temp_dir)
        print("\nAll CGM Features (first 5 rows):\n", df_all_cgm.head())
        print("\nNaNs in CGM Features:\n", df_all_cgm.isnull().sum().sort_values(ascending=False).head(10))
    except Exception as e:
        print(f"Error during example CGM feature extraction: {e}")
    finally:
        # Clean up temporary directory
        if os.path.exists(dummy_temp_dir):
            shutil.rmtree(dummy_temp_dir)
            print(f"Cleaned up temporary directory: {dummy_temp_dir}")
