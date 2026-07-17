import pandas as pd
import numpy as np
import os
from datetime import datetime

def extract_omop_features(clinical_data_path):
    """
    Extracts and aggregates features from OMOP clinical tables.
    Applies a label leakage guard to exclude diabetes-related conditions/measurements.

    Args:
        clinical_data_path (str): Path to the directory containing OMOP CSV files.

    Returns:
        pd.DataFrame: A DataFrame with one row per person_id and aggregated features.
    """
    print(f"Extracting OMOP features from: {clinical_data_path}")

    # Load core tables
    df_person = pd.read_csv(os.path.join(clinical_data_path, "person.csv"))
    df_condition = pd.read_csv(os.path.join(clinical_data_path, "condition_occurrence.csv"))
    df_measurement = pd.read_csv(os.path.join(clinical_data_path, "measurement.csv"))
    df_observation = pd.read_csv(os.path.join(clinical_data_path, "observation.csv"))
    df_procedure = pd.read_csv(os.path.join(clinical_data_path, "procedure_occurrence.csv"))
    df_visit = pd.read_csv(os.path.join(clinical_data_path, "visit_occurrence.csv"))

    # Start with person demographics
    # Ensure person_id is int for consistent merging later
    df_features = df_person[["person_id", "gender_concept_id", "year_of_birth", "race_concept_id", "ethnicity_concept_id"]].copy()
    df_features["person_id"] = df_features["person_id"].astype(int)

    current_year = datetime.now().year
    df_features["omop_age"] = current_year - df_features["year_of_birth"]
    df_features = df_features.drop(columns=["year_of_birth"])

    # Map gender concept ID to a more readable feature if possible (example mapping)
    gender_map = {8507: "Male", 8532: "Female"} # Common OMOP concept IDs for gender
    df_features["omop_gender"] = df_features["gender_concept_id"].map(gender_map).fillna("Other")
    df_features = pd.get_dummies(df_features, columns=["omop_gender"], prefix="omop_gender", drop_first=True) # One-hot encode
    df_features = df_features.drop(columns=["gender_concept_id"]) # Drop original concept ID

    # --- Apply Label Leakage Guard ---
    # Keywords to exclude (case-insensitive) for conditions and measurements
    exclude_keywords = ["diabetes", "dm2", "predm", "a1c", "hemoglobin a1c"]
    exclude_regex = "|".join(exclude_keywords)

    # Filter conditions: exclude conditions whose source value mentions diabetes-related terms
    df_condition_filtered = df_condition[
        ~df_condition["condition_source_value"].str.contains(exclude_regex, case=False, na=False)
    ].copy()
    df_condition_filtered["person_id"] = df_condition_filtered["person_id"].astype(int)

    # Filter measurements: exclude measurements whose source value or value_source_value mentions diabetes-related terms
    df_measurement_filtered = df_measurement[
        ~(df_measurement["measurement_source_value"].str.contains(exclude_regex, case=False, na=False) |
          (df_measurement["value_source_value"].fillna("").str.contains(exclude_regex, case=False, na=False)))
    ].copy()
    df_measurement_filtered["person_id"] = df_measurement_filtered["person_id"].astype(int)

    # Filter observations: exclude observations whose value_source_value mentions diabetes-related terms
    df_observation_filtered = df_observation[
        ~df_observation["value_source_value"].fillna("").str.contains(exclude_regex, case=False, na=False)
    ].copy()
    df_observation_filtered["person_id"] = df_observation_filtered["person_id"].astype(int)

    # --- Aggregate Features ---

    # 1. Condition Aggregation: counts and specific indicators
    condition_counts = df_condition_filtered.groupby("person_id").agg(
        omop_total_conditions=("condition_source_value", "count"),
        omop_unique_conditions=("condition_source_value", lambda x: x.nunique())
    ).reset_index()
    df_features = pd.merge(df_features, condition_counts, on="person_id", how="left").fillna(0)

    # Example: Binary indicator for specific common conditions (not diabetes-related)
    common_conditions = ["Hypertension", "Asthma", "Osteoporosis", "Hyperlipidemia"]
    for cond in common_conditions:
        df_features[f"omop_condition_{cond}_indicator"] = df_condition_filtered[
            df_condition_filtered["condition_source_value"].str.contains(cond, case=False, na=False)
        ].groupby("person_id").size().gt(0).astype(int).reindex(df_features["person_id"], fill_value=0)

    # 2. Measurement Aggregation: mean, min, max, std for numerical measurements
    df_measurement_numeric = df_measurement_filtered.dropna(subset=["value_as_number"])
    # Aggregate common numerical measurements (e.g., BP Systolic, Diastolic, Weight, Height, Cholesterol)
    # Note: The actual dataset might have different measurement_source_values. These are examples.
    measurements_to_aggregate = {
        "BP Systolic": "omop_bp_systolic",
        "BP Diastolic": "omop_bp_diastolic",
        "Weight": "omop_weight",
        "Height": "omop_height",
        "Cholesterol": "omop_cholesterol",
        "LDL Cholesterol": "omop_ldl_cholesterol",
        "HDL Cholesterol": "omop_hdl_cholesterol"
    }

    for source_val, feature_prefix in measurements_to_aggregate.items():
        agg_df = df_measurement_numeric[df_measurement_numeric["measurement_source_value"].str.contains(source_val, case=False, na=False)].groupby("person_id")["value_as_number"].agg(
            mean='mean', std='std', min='min', max='max' # Changed to string aliases for FutureWarning
        ).reset_index()
        agg_df.columns = ["person_id"] + [f"{feature_prefix}_{col}" for col in agg_df.columns[1:]]
        df_features = pd.merge(df_features, agg_df, on="person_id", how="left")

    # 3. Procedure Aggregation: counts
    df_procedure["person_id"] = df_procedure["person_id"].astype(int)
    procedure_counts = df_procedure.groupby("person_id").agg(
        omop_total_procedures=("procedure_source_value", "count"),
        omop_unique_procedures=("procedure_source_value", lambda x: x.nunique())
    ).reset_index()
    df_features = pd.merge(df_features, procedure_counts, on="person_id", how="left").fillna(0)

    # 4. Visit Aggregation: counts
    df_visit["person_id"] = df_visit["person_id"].astype(int)
    visit_counts = df_visit.groupby("person_id").agg(
        omop_total_visits=("visit_occurrence_id", "count"), # Assuming visit_occurrence_id as a unique identifier for visits
        omop_unique_visits=("visit_concept_id", lambda x: x.nunique())
    ).reset_index()
    df_features = pd.merge(df_features, visit_counts, on="person_id", how="left").fillna(0)

    # 5. Observation Aggregation: specific indicators
    # Example: Smoking status, Alcohol use (assuming these are in value_source_value for 'observation_source_value')
    # This part can be highly dataset-specific, so adding a general approach for common observations
    common_observations = ["Smoking Status", "Alcohol Use", "Exercise Frequency"]
    for obs_type in common_observations:
        obs_df = df_observation_filtered[df_observation_filtered["observation_source_value"].str.contains(obs_type, case=False, na=False)].copy()
        if not obs_df.empty:
            # For simplicity, create a binary indicator if any record exists for this observation type
            df_features[f"omop_observation_{obs_type.replace(' ', '_')}_indicator"] = obs_df.groupby("person_id").size().gt(0).astype(int).reindex(df_features["person_id"], fill_value=0)

            # If there are specific categorical values to one-hot encode, do it here.
            # For example, for "Smoking Status":
            if obs_type == "Smoking Status":
                smoking_dummies = obs_df.pivot_table(index="person_id", columns="value_source_value", aggfunc='size', fill_value=0)
                smoking_dummies = smoking_dummies.applymap(lambda x: 1 if x > 0 else 0) # Convert counts to binary indicators
                smoking_dummies.columns = [f"omop_smoking_{col.replace(' ', '_')}" for col in smoking_dummies.columns]
                df_features = pd.merge(df_features, smoking_dummies, on="person_id", how="left").fillna(0)

    # Final cleanup: fill any remaining NaNs from merges with 0 or a suitable value
    # For this project, we explicitly handle missing modalities during fusion, but here we can fill NaNs from non-existent clinical records for a person
    # Note: `fillna(0)` can be problematic for some features (e.g., mean of 0 vs. missing). Document this choice.
    df_features = df_features.fillna(0) # Filling NaNs that arise from left joins where a person has no conditions/measurements/procedures/visits

    print(f"Extracted OMOP features for {len(df_features)} participants. Shape: {df_features.shape}")
    print(f"OMOP features with NaN counts after aggregation:\n{df_features.isnull().sum().sum()}")
    return df_features

# Example usage for testing (will be called from run_training_testing.py)
if __name__ == '__main__':
    # Use the actual clinical data path for local testing
    clinical_data_path = "/workplace/dataset_candidate/clinical_data"

    omop_features_df = extract_omop_features(clinical_data_path)
    print("\nOMOP Features (first 5 rows):\n", omop_features_df.head())
    print("\nNaNs in OMOP Features:\n", omop_features_df.isnull().sum().sort_values(ascending=False).head(10))
    print("\nColumns in OMOP Features:\n", omop_features_df.columns.tolist()[:10])
