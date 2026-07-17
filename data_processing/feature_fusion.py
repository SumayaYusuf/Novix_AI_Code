
import pandas as pd
import numpy as np

def fuse_features(df_labels, df_wearable, df_cgm, df_omop):
    """
    Fuses features from wearable, CGM, and OMOP modalities into a single DataFrame per participant.
    Handles missing modalities by ensuring all participants are present and filling missing feature values with 0.

    Args:
        df_labels (pd.DataFrame): DataFrame with person_id, label, and insulin_dependent status.
        df_wearable (pd.DataFrame): DataFrame with wearable features.
        df_cgm (pd.DataFrame): DataFrame with CGM features.
        df_omop (pd.DataFrame): DataFrame with OMOP clinical features.

    Returns:
        pd.DataFrame: A single DataFrame with fused features and labels, indexed by person_id.
        pd.Series: A Series of labels aligned with the fused features.
        pd.Series: A Series indicating insulin_dependent status aligned with the fused features.
    """
    print("Starting feature fusion...")

    # Use the labels DataFrame as the base to ensure all target participants are included
    # And to get the correct person_ids and labels
    fused_df = df_labels.set_index("person_id")

    # Merge each modality using a left join to keep all participants from the labels DataFrame
    # Missing modalities for a participant will result in NaN for those features
    fused_df = fused_df.merge(df_wearable.set_index("person_id"), left_index=True, right_index=True, how="left", suffixes=["", "_wearable_dup"])
    fused_df = fused_df.merge(df_cgm.set_index("person_id"), left_index=True, right_index=True, how="left", suffixes=["", "_cgm_dup"])
    fused_df = fused_df.merge(df_omop.set_index("person_id"), left_index=True, right_index=True, how="left", suffixes=["", "_omop_dup"])

    # Drop any duplicate columns that might arise from merge if a column name existed in multiple DFs (shouldn\'t happen with proper prefixing)
    fused_df = fused_df.loc[:,~fused_df.columns.duplicated()].copy() # Keep only first occurrence of duplicate columns

    # Separate labels and insulin_dependent status before filling NaNs in features
    labels = fused_df["label"]
    insulin_dependent_status = fused_df["insulin_dependent"]
    features_df = fused_df.drop(columns=["label", "insulin_dependent"])

    # Handle missing modalities: fill NaNs with 0.
    # This is an explicit choice to treat missing modality data as a zero-value
    # or absence of that feature, rather than imputing with synthetic values.
    # This also covers cases where specific features within a modality might be NaN (e.g., if a wearable signal file was empty).
    print(f"Initial number of NaN values in fused features: {features_df.isnull().sum().sum()}")
    features_df = features_df.fillna(0)
    print(f"Number of NaN values after filling with 0: {features_df.isnull().sum().sum()}")

    print(f"Fused features shape: {features_df.shape}")
    print(f"Labels shape: {labels.shape}")

    # Final check for any remaining NaNs (should be 0 after fillna)
    if features_df.isnull().sum().sum() > 0:
        print("WARNING: NaNs still present in fused features after fillna(0)!")

    return features_df, labels, insulin_dependent_status

# Example usage for testing (will be called from run_training_testing.py)
if __name__ == '__main__':
    # Create dummy dataframes for testing fusion
    dummy_labels = pd.DataFrame({
        'person_id': [101, 102, 103, 104, 105],
        'label': [0, 1, 0, 1, 1],
        'insulin_dependent': [False, False, False, True, False]
    })

    dummy_wearable = pd.DataFrame({
        'person_id': [101, 102, 104],
        'wearable_hr_mean': [65.0, 70.0, 68.0],
        'wearable_steps_max': [10000, 8000, 12000]
    })

    dummy_cgm = pd.DataFrame({
        'person_id': [101, 103, 104],
        'cgm_G360_eA1c': [5.5, 6.0, 7.1],
        'cgm_G360_MAGE': [20.1, 35.5, 40.2]
    })

    dummy_omop = pd.DataFrame({
        'person_id': [102, 103, 105],
        'omop_age': [45, 50, 60],
        'omop_total_conditions': [2, 1, 3]
    })

    fused_X, fused_y, fused_insulin = fuse_features(dummy_labels, dummy_wearable, dummy_cgm, dummy_omop)

    print("\nFused Features (first 5 rows):\n", fused_X.head())
    print("\nFused Labels:\n", fused_y)
    print("\nFused Insulin Dependent Status:\n", fused_insulin)
    print("\nNaNs in Fused Features (should be 0):", fused_X.isnull().sum().sum())
