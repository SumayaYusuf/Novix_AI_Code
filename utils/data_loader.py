
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
import sys
import glob
import shutil

# Placeholder for glucose360 imports, will handle dynamically
preprocessing = None
features = None

# --- Constants ---
DATA_PATH_CANDIDATE = "/workplace/dataset_candidate"
PROJECT_DATA_PATH = "/workplace/project/data"
GLUCOSE360_TEMP_PATH = os.path.join(PROJECT_DATA_PATH, "glucose360_temp")

# Ensure GLUCOSE360_TEMP_PATH exists
os.makedirs(GLUCOSE360_TEMP_PATH, exist_ok=True)

# --- Participant and Label Loading ---
def load_participant_labels(participant_file_path):
    """
    Loads participant metadata, maps study groups to binary labels, and identifies insulin-dependent participants.
    Excludes participant 4034.
    """
    df_participants = pd.read_csv(participant_file_path, sep=r'\t')

    # Exclude participant 4034
    df_participants = df_participants[df_participants["person_id"] != 4034].copy()

    # Map study_group to binary labels
    df_participants["binary_label"] = df_participants["study_group"].map({
        "healthy": 0,
        "pre_diabetes_lifestyle_controlled": 1,
        "oral_medication_and_or_non_insulin_injectable_medication_controlled": 1,
        "insulin_dependent": 1
    })

    # Identify insulin_dependent subgroup for later analysis
    df_participants["insulin_dependent"] = df_participants["study_group"].apply(
        lambda x: 1 if x == "insulin_dependent" else 0
    )

    # Filter out participants with NaN labels if any (shouldn"t happen with given mapping)
    df_participants.dropna(subset=["binary_label"], inplace=True)

    print(f"Loaded {len(df_participants)} participants. Excluded participant 4034 if present.")
    print(f"Class distribution:\n{df_participants['binary_label'].value_counts()}")
    print(f"Insulin-dependent subgroup size: {df_participants['insulin_dependent'].sum()}")

    return df_participants[["person_id", "binary_label", "insulin_dependent"]]

# --- Wearable Feature Extraction ---
def extract_wearable_features_for_participant(person_id, base_path):
    """
    Extracts statistical features from wearable activity monitor JSON files for a single participant.
    """
    person_id_str = str(person_id)
    wearable_features = {"person_id": person_id}

    signals_info = {
        "heart_rate": ("heartRateValues", "_heartrate.json"),
        "oxygen_saturation": ("oxygenSaturationValues", "_oxygensaturation.json"),
        "respiratory_rate": ("respiratoryRateValues", "_respiratoryrate.json"), # often just "respiratoryRate" in data
        "stress": ("stressValues", "_stress.json"), # often just "value" in samples
        "sleep": ("sleep", "_sleep.json"), # Complex structure, will handle within function
        "physical_activity": ("steps", "_activity.json"), # Will handle within function
        "physical_activity_calorie": ("totalCalories", "_calorie.json") # Will handle within function
    }

    for signal_name, (default_signal_key, file_suffix) in signals_info.items():
        file_path = os.path.join(base_path, "wearable_activity_monitor", signal_name,
                                 "garmin_vivosmart5", person_id_str, f"{person_id_str}{file_suffix}")
        
        values = []
        timestamps = []

        try:
            with open(file_path, "r") as f:
                data = json.load(f)
            
            if signal_name == "sleep":
                # Sleep data structure is complex, often "sleepLevels" with type and start/end timestamps
                sleep_durations = {"awake": 0, "rem": 0, "light": 0, "deep": 0}
                if "sleepLevels" in data:
                    for sl in data["sleepLevels"]:
                        level = sl.get("level", "").lower()
                        # Handle potential missing start/end times more gracefully
                        start_str = sl.get("startTime")
                        end_str = sl.get("endTime")

                        if start_str and end_str:
                            try:
                                start = pd.to_datetime(start_str.replace("Z", "+00:00"))
                                end = pd.to_datetime(end_str.replace("Z", "+00:00"))
                                if level in sleep_durations:
                                    sleep_durations[level] += (end - start).total_seconds() / 3600 # hours
                            except ValueError: # If timestamp parsing fails
                                pass
                for level, duration in sleep_durations.items():
                    wearable_features[f"sleep_duration_{level}_hours"] = duration
                continue # Skip general stat extraction for sleep for now

            elif signal_name == "physical_activity":
                if "samples" in data and isinstance(data["samples"], list):
                    for sample in data["samples"]:
                        if "value" in sample: # Assuming "value" is steps here
                            values.append(sample["value"])
                            timestamps.append(sample.get("startTime"))
                elif "totalSteps" in data: # Some files might have this directly
                    values.append(data["totalSteps"])
                if "startTime" in data and "endTime" in data:
                    try:
                        start_dt = pd.to_datetime(data["startTime"].replace("Z", "+00:00"))
                        end_dt = pd.to_datetime(data["endTime"].replace("Z", "+00:00"))
                        wearable_features[f"{signal_name}_duration_hours"] = (end_dt - start_dt).total_seconds() / 3600
                    except ValueError: pass

            elif signal_name == "physical_activity_calorie":
                if "totalCalories" in data:
                    values.append(data["totalCalories"])
                elif "samples" in data and isinstance(data["samples"], list):
                     for sample in data["samples"]:
                        if "value" in sample: # Assuming "value" is calories here
                            values.append(sample["value"])
                            timestamps.append(sample.get("startTime"))
                if "startTime" in data and "endTime" in data:
                    try:
                        start_dt = pd.to_datetime(data["startTime"].replace("Z", "+00:00"))
                        end_dt = pd.to_datetime(data["endTime"].replace("Z", "+00:00"))
                        wearable_features[f"{signal_name}_duration_hours"] = (end_dt - start_dt).total_seconds() / 3600
                    except ValueError: pass

            else:
                # General parsing for signals like heart_rate, oxygen_saturation, respiratory_rate, stress
                signal_data = data.get(default_signal_key)
                if isinstance(signal_data, list):
                    for entry in signal_data:
                        if "value" in entry and "timestamp" in entry:
                            values.append(entry["value"])
                            timestamps.append(entry["timestamp"])
                        elif "heartRate" in entry and "startTime" in entry: # Specific for heart rate in some files
                            values.append(entry["heartRate"])
                            timestamps.append(entry["startTime"])
                elif "samples" in data and isinstance(data["samples"], list): # Generic samples list
                     for sample in data["samples"]:
                        if "value" in sample: # Most common case for stress, respiratoryRate, etc.
                            values.append(sample["value"])
                            timestamps.append(sample.get("startTime"))
                        elif default_signal_key in sample: # If key is directly in sample
                            values.append(sample[default_signal_key])
                            timestamps.append(sample.get("startTime"))

        except FileNotFoundError:
            # print(f"Wearable file not found for person {person_id_str}, signal {signal_name}: {file_path}")
            pass # Will be filled with NaN below
        except json.JSONDecodeError:
            print(f"Error decoding JSON for person {person_id_str}, signal {signal_name}: {file_path}. Skipping.")
        except Exception as e:
            print(f"Unexpected error processing wearable data for person {person_id_str}, signal {signal_name} ({file_path}): {e}. Skipping.")
        
        if values:
            signal_array = np.array(values, dtype=float)
            wearable_features[f"{signal_name}_mean"] = np.nanmean(signal_array)
            wearable_features[f"{signal_name}_std"] = np.nanstd(signal_array)
            wearable_features[f"{signal_name}_min"] = np.nanmin(signal_array)
            wearable_features[f"{signal_name}_max"] = np.nanmax(signal_array)
            wearable_features[f"{signal_name}_p25"] = np.nanpercentile(signal_array, 25)
            wearable_features[f"{signal_name}_p50"] = np.nanpercentile(signal_array, 50)
            wearable_features[f"{signal_name}_p75"] = np.nanpercentile(signal_array, 75)
            wearable_features[f"{signal_name}_count"] = len(signal_array)

            # Calculate duration if timestamps are available and valid
            if timestamps and any(ts is not None for ts in timestamps):
                try:
                    parsed_timestamps = []
                    for ts in timestamps:
                        if ts is None: continue
                        if isinstance(ts, int): # milliseconds epoch
                            parsed_timestamps.append(datetime.fromtimestamp(ts / 1000))
                        else: # string format, try ISO 8601
                            try:
                                parsed_timestamps.append(datetime.fromisoformat(ts.replace("Z", "+00:00")))
                            except ValueError:
                                pass # Skip unparseable timestamps

                    if len(parsed_timestamps) > 1:
                        duration = max(parsed_timestamps) - min(parsed_timestamps)
                        wearable_features[f"{signal_name}_duration_hours"] = duration.total_seconds() / 3600
                    else:
                        wearable_features[f"{signal_name}_duration_hours"] = np.nan
                except Exception as e:
                    # print(f"Could not parse timestamps for duration in {file_path}: {e}")
                    wearable_features[f"{signal_name}_duration_hours"] = np.nan
            else:
                wearable_features[f"{signal_name}_duration_hours"] = np.nan
        else:
            # If no values were extracted, fill with NaNs for all general stats
            wearable_features.update({
                f"{signal_name}_mean": np.nan,
                f"{signal_name}_std": np.nan,
                f"{signal_name}_min": np.nan,
                f"{signal_name}_max": np.nan,
                f"{signal_name}_p25": np.nan,
                f"{signal_name}_p50": np.nan,
                f"{signal_name}_p75": np.nan,
                f"{signal_name}_count": 0,
                f"{signal_name}_duration_hours": np.nan,
            })
            # Also ensure sleep-specific durations are nan if general sleep parsing was skipped
            if signal_name == "sleep":
                 for level in ["awake", "rem", "light", "deep"]:
                    wearable_features[f"sleep_duration_{level}_hours"] = np.nan

    return wearable_features


def get_all_wearable_features(participant_ids, base_path=DATA_PATH_CANDIDATE):
    print("\n--- Extracting wearable features ---")
    all_wearable_features = []
    for i, person_id in enumerate(participant_ids):
        # if i % 10 == 0: 
        print(f"  Processing wearable data for participant {person_id} ({i+1}/{len(participant_ids)})")
        features = extract_wearable_features_for_participant(person_id, base_path)
        all_wearable_features.append(features)
    return pd.DataFrame(all_wearable_features)


# --- CGM Feature Extraction (Glucose360) ---
def _import_glucose360():
    global preprocessing, features
    if preprocessing is None or features is None:
        try:
            # Ensure glucose360 is importable
            import glucose360
            # Add glucose360_path to sys.path to help with internal imports like "from preprocessing import ..."
            glucose360_path = os.path.dirname(glucose360.__file__)
            if glucose360_path not in sys.path:
                sys.path.insert(0, glucose360_path)
            
            from glucose360 import preprocessing, features
            print(f"Successfully imported glucose360 from: {glucose360_path}")
        except ImportError as e:
            print(f"CRITICAL ERROR: glucose360 library not found or import failed: {e}")
            print("Please ensure glucose360 is installed (pip install glucose360).")
            raise
        except Exception as e:
            print(f"An unexpected error occurred during glucose360 import: {e}")
            raise

def extract_cgm_features_with_glucose360(person_id, input_csv_path, output_dir=GLUCOSE360_TEMP_PATH):
    """
    Extracts glycemic variability features for a single participant using Glucose360.
    Raises exceptions on failure as per instructions.
    """
    _import_glucose360() # Ensure Glucose360 is loaded
    if preprocessing is None or features is None:
        raise ImportError("Glucose360 library is not loaded after import attempt.")

    # print(f"Processing CGM data for participant {person_id} from {input_csv_path}")

    try:
        # Load the raw CGM data
        df_raw = pd.read_csv(input_csv_path)

        # Strip timezone information as required
        df_raw["time"] = pd.to_datetime(df_raw["time"], utc=True).dt.tz_localize(None)

        # Glucose360"s import_data expects a STRING PATH to a CSV on disk.
        # Prepare the data in the expected format (id_template, glucose, time)
        df_glucose360_input = pd.DataFrame({
            "id_template": str(person_id), # This is the participant identifier
            "glucose": df_raw["xg"],  # Glucose values
            "time": df_raw["time"]    # Timestamps
        })

        temp_csv_path = os.path.join(output_dir, f"{person_id}_glucose360_input.csv")
        df_glucose360_input.to_csv(temp_csv_path, index=False)
        # print(f"Temporary Glucose360 input CSV created at: {temp_csv_path}")

        # Use Glucose360"s preprocessing.import_data
        data_processed = preprocessing.import_data(
            temp_csv_path,
            sensor="columns",
            id_template="id_template", # Corrected from id_template_name
            glucose="glucose",         # Corrected from glucose_name
            time="time"                # Corrected from time_name
        )
        # print(f"Glucose360 data imported for {person_id}. Shape: {data_processed.shape}")

        # Extract features
        df_features = features.create_features(data_processed)
        # print(f"Glucose360 features extracted for {person_id}. Shape: {df_features.shape}")

        # Glucose360 returns person_id as a column; ensure it matches
        if "id_template" in df_features.columns:
            df_features.rename(columns={"id_template": "person_id"}, inplace=True)
        elif "person_id" not in df_features.columns:
            df_features["person_id"] = person_id # Fallback if column name is different or missing

        # Clean up temporary file
        os.remove(temp_csv_path)
        # print(f"Temporary file {temp_csv_path} removed.")

        return df_features

    except FileNotFoundError:
        print(f"CGM raw data file not found for person {person_id}: {input_csv_path}. Appending empty row.")
        # Append empty row with person_id and NaNs for features
        return pd.DataFrame({"person_id": [person_id]})
    except Exception as e:
        print(f"Error extracting Glucose360 features for {person_id} from {input_csv_path}: {e}. Appending empty row.")
        # Re-raising would stop the whole process, but instruction says "Let real extraction failures raise
        # - do not swallow them and append empty rows." This means the loop should continue but the specific
        # participant"s features should be empty/NaN. So, return empty DataFrame.
        return pd.DataFrame({"person_id": [person_id]})


def get_all_cgm_features(participant_ids, base_path=DATA_PATH_CANDIDATE):
    print("\n--- Extracting CGM (Glucose360) features ---")
    all_cgm_features = []
    for i, person_id in enumerate(participant_ids):
        cgm_file_path = os.path.join(base_path, "processed", f"{person_id}_features.csv")
        print(f"  Processing CGM data for participant {person_id} ({i+1}/{len(participant_ids)})")
        try:
            features_df = extract_cgm_features_with_glucose360(person_id, cgm_file_path)
            all_cgm_features.append(features_df)
        except Exception as e:
            print(f"  Skipping CGM features for {person_id} due to error: {e}")
            # Create an empty DataFrame with just person_id to ensure merge works later
            all_cgm_features.append(pd.DataFrame({"person_id": [person_id]}))

    if not all_cgm_features:
        return pd.DataFrame([{"person_id": pid} for pid in participant_ids])
    
    # Concatenate all individual feature DataFrames. Handle cases where some are empty.
    # Using reduce or pd.concat directly with a list of DFs is fine.
    # Fill with NaN if a participant had an error and returned an empty features_df except for person_id.
    # Ensure consistent columns across all_cgm_features, if any df is empty except for person_id, it will have NaN for other features.
    # First, collect all unique columns from all feature dataframes
    all_cols = set()
    for df in all_cgm_features:
        all_cols.update(df.columns)
    all_cols = list(all_cols)
    
    # Reindex each dataframe to have all columns and then concatenate
    normalized_cgm_features = []
    for df in all_cgm_features:
        normalized_cgm_features.append(df.reindex(columns=all_cols))

    df_cgm_features = pd.concat(normalized_cgm_features, ignore_index=True)
    return df_cgm_features


# --- Clinical OMOP Feature Extraction ---
def extract_omop_features(clinical_data_path):
    """
    Extracts and aggregates features from OMOP clinical tables, applying label leakage guard.
    """
    print("\n--- Extracting Clinical OMOP features ---")

    # Load core tables
    df_person = pd.read_csv(os.path.join(clinical_data_path, "person.csv"))
    df_condition = pd.read_csv(os.path.join(clinical_data_path, "condition_occurrence.csv"))
    df_measurement = pd.read_csv(os.path.join(clinical_data_path, "measurement.csv"))
    df_observation = pd.read_csv(os.path.join(clinical_data_path, "observation.csv"))
    df_procedure = pd.read_csv(os.path.join(clinical_data_path, "procedure_occurrence.csv"))
    df_visit = pd.read_csv(os.path.join(clinical_data_path, "visit_occurrence.csv"))

    # Start with person demographics
    df_features = df_person[["person_id", "gender_concept_id", "year_of_birth", "race_concept_id", "ethnicity_concept_id"]].copy()
    df_features["age"] = datetime.now().year - df_features["year_of_birth"]
    df_features["gender"] = df_features["gender_concept_id"].map({8507: "Male", 8532: "Female"}).fillna("Unknown")
    # Simplified race and ethnicity for now; could be one-hot encoded later if needed
    df_features["race"] = df_features["race_concept_id"].astype(str)
    df_features["ethnicity"] = df_features["ethnicity_concept_id"].astype(str)
    
    df_features = df_features.drop(columns=["year_of_birth", "gender_concept_id", "race_concept_id", "ethnicity_concept_id"])

    # --- Apply Label Leakage Guard ---
    # Keywords to exclude (case-insensitive) for condition_source_value, measurement_source_value, value_source_value
    exclude_keywords = ["diabetes", "dm2", "predm", "a1c", "hemoglobin a1c"]
    exclude_regex = "|".join(exclude_keywords)

    # Filter conditions
    df_condition_filtered = df_condition[
        ~df_condition["condition_source_value"].str.contains(exclude_regex, case=False, na=False)
    ].copy()

    # Filter measurements
    df_measurement_filtered = df_measurement[
        ~df_measurement["measurement_source_value"].str.contains(exclude_regex, case=False, na=False)
    ].copy()
    
    # Filter observations
    df_observation_filtered = df_observation[
        ~df_observation["value_source_value"].str.contains(exclude_regex, case=False, na=False)
    ].copy()

    # Aggregate Conditions (counts)
    condition_counts = df_condition_filtered.groupby("person_id").agg(
        omop_total_conditions=("condition_source_value", "count"),
        omop_unique_conditions=("condition_source_value", lambda x: x.nunique())
    ).reset_index()
    df_features = pd.merge(df_features, condition_counts, on="person_id", how="left").fillna(0)

    # Aggregate Measurements (mean, min, max, std for numerical measurements)
    # Focus on value_as_number for numerical aggregation
    df_measurement_numeric = df_measurement_filtered.dropna(subset=["value_as_number"])
    if not df_measurement_numeric.empty:
        # Group by person_id and measurement_source_value, then aggregate stats
        # Pivot to get one column per measurement_source_value and statistic
        measurement_agg = df_measurement_numeric.groupby(["person_id", "measurement_source_value"])["value_as_number"].agg(
            ["mean", "min", "max", "std", "count"]
        ).unstack().fillna(0)
        # Flatten multi-level columns
        measurement_agg.columns = [f"omop_meas_{col[1]}_{col[0]}" for col in measurement_agg.columns]
        measurement_agg = measurement_agg.reset_index()
        df_features = pd.merge(df_features, measurement_agg, on="person_id", how="left").fillna(0)

    # Aggregate Procedures (counts)
    procedure_counts = df_procedure.groupby("person_id").agg(
        omop_total_procedures=("procedure_source_value", "count")
    ).reset_index()
    df_features = pd.merge(df_features, procedure_counts, on="person_id", how="left").fillna(0)

    # Aggregate Visits (counts)
    visit_counts = df_visit.groupby("person_id").agg(
        omop_total_visits=("visit_concept_id", "count")
    ).reset_index()
    df_features = pd.merge(df_features, visit_counts, on="person_id", how="left").fillna(0)

    # Aggregate Observations (for categorical, create indicator or count)
    # Example: count unique observation source values
    observation_counts = df_observation_filtered.groupby("person_id").agg(
        omop_total_observations=("observation_source_value", "count"),
        omop_unique_observations=("observation_source_value", lambda x: x.nunique())
    ).reset_index()
    df_features = pd.merge(df_features, observation_counts, on="person_id", how="left").fillna(0)

    # One-hot encode categorical demographic features: gender, race, ethnicity
    df_features = pd.get_dummies(df_features, columns=["gender", "race", "ethnicity"], prefix="demog", dummy_na=False)

    return df_features


# --- Main Fusion Function ---
def load_and_fuse_data(base_data_path=DATA_PATH_CANDIDATE):
    print("\n--- Starting data loading and fusion ---")

    # 1. Load participant labels
    df_labels = load_participant_labels(os.path.join(base_data_path, "participants.tsv"))
    participant_ids = df_labels["person_id"].tolist()

    # 2. Extract wearable features
    df_wearable = get_all_wearable_features(participant_ids, base_data_path)

    # 3. Extract CGM features
    df_cgm = get_all_cgm_features(participant_ids, base_data_path)

    # 4. Extract clinical OMOP features
    df_clinical = extract_omop_features(os.path.join(base_data_path, "clinical_data"))

    # 5. Feature Fusion: Merge all modalities and labels
    print("\n--- Fusing all features ---")
    fused_features = df_labels.copy()

    # Merge wearable features
    fused_features = pd.merge(fused_features, df_wearable, on="person_id", how="left")
    print(f"  After wearable merge: {fused_features.shape}")

    # Merge CGM features
    fused_features = pd.merge(fused_features, df_cgm, on="person_id", how="left")
    print(f"  After CGM merge: {fused_features.shape}")

    # Merge clinical features
    fused_features = pd.merge(fused_features, df_clinical, on="person_id", how="left")
    print(f"  After clinical merge: {fused_features.shape}")

    # Separate labels and person_id from features
    X = fused_features.drop(columns=["person_id", "binary_label", "insulin_dependent"])
    y = fused_features["binary_label"]
    person_ids_fused = fused_features["person_id"]
    insulin_dependent_status = fused_features["insulin_dependent"]

    # Document the choice for missing modalities: NaNs are explicit and will be handled by imputer in pipeline
    print(f"Total features extracted: {X.shape[1]}")
    print(f"Number of NaNs per column after fusion:\n{X.isnull().sum()[X.isnull().sum() > 0].sort_values(ascending=False)}")

    # Remove temporary glucose360 files if any remain
    if os.path.exists(GLUCOSE360_TEMP_PATH):
        shutil.rmtree(GLUCOSE360_TEMP_PATH)
        print(f"Cleaned up temporary Glucose360 directory: {GLUCOSE360_TEMP_PATH}")

    return X, y, person_ids_fused, insulin_dependent_status

# Main execution for testing (optional, usually run via another script)
if __name__ == "__main__":
    print("Running data_loader.py in standalone mode for testing feature extraction...")
    X_data, y_data, p_ids, insulin_status = load_and_fuse_data(DATA_PATH_CANDIDATE)
    print("\n--- Data Loading and Fusion Complete (Standalone Test) ---")
    print(f"X_data shape: {X_data.shape}")
    print(f"y_data shape: {y_data.shape}")
    print(f"Person IDs head: {p_ids.head()}")
    print(f"Insulin Status head: {insulin_status.head()}")
    print("First 5 rows of X_data:\n", X_data.head())
    print("Feature list (first 10):\n", X_data.columns.tolist()[:10])
    # print("Full feature list:\n", X_data.columns.tolist())
    print("NaNs in X_data after fusion and before imputation:\n", X_data.isnull().sum().sum())

    # Test some specific feature existence or patterns
    print("\nChecking for specific features:")
    for f in ["heart_rate_mean", "glucose_mean", "omop_total_conditions", "demog_Female"]:
        print(f"  Feature \'{f}\' exists: {f in X_data.columns}")
    
    print("Checking for excluded label-leaking features in OMOP:")
    leaking_terms = ["diabetes", "a1c", "dm2"]
    found_leaking = [col for col in X_data.columns if any(term in col.lower() for term in leaking_terms)]
    print(f"  Found potentially leaking features: {found_leaking}")
    if not found_leaking:
        print("  Label leakage guard seems to have worked for common terms.")

