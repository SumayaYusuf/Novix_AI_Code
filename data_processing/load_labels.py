
import pandas as pd
import os

def load_participant_labels(data_path, exclude_person_id=4034):
    """
    Loads participant labels from participants.tsv, maps study groups to binary labels,
    and excludes a specified participant.

    Args:
        data_path (str): Path to the directory containing participants.tsv.
        exclude_person_id (int): The person_id to exclude from the dataset.

    Returns:
        pd.DataFrame: A DataFrame with person_id and binary labels (0: healthy, 1: diabetic).
    """
    file_path = os.path.join(data_path, "participants.tsv")
    df_participants = pd.read_csv(file_path, sep='\t')

    # Map study_group to binary labels
    # Class 0: healthy
    # Class 1: pre_diabetes_lifestyle_controlled, oral_medication_and_or_non_insulin_injectable_medication_controlled, insulin_dependent
    label_mapping = {
        'healthy': 0,
        'pre_diabetes_lifestyle_controlled': 1,
        'oral_medication_and_or_non_insulin_injectable_medication_controlled': 1,
        'insulin_dependent': 1
    }
    df_participants['label'] = df_participants['study_group'].map(label_mapping)

    # Exclude participant 4034
    df_participants = df_participants[df_participants['person_id'] != exclude_person_id]

    # Filter out participants for whom a label could not be determined (e.g., NaN after mapping)
    df_participants = df_participants.dropna(subset=['label'])

    # Convert label to integer type
    df_participants['label'] = df_participants['label'].astype(int)

    # Identify insulin-dependent participants for subgroup analysis later
    df_participants['insulin_dependent'] = df_participants['study_group'] == 'insulin_dependent'

    print(f"Loaded labels for {len(df_participants)} participants.")
    print("Class distribution:\n", df_participants['label'].value_counts())

    return df_participants[['person_id', 'label', 'insulin_dependent']]

# Example usage (will be called from run_training_testing.py)
if __name__ == '__main__':
    # Assuming data is copied to /workplace/project/data in the main script
    # For testing, we'll use the original dataset path for now
    current_data_path = "/workplace/dataset_candidate"
    labels_df = load_participant_labels(current_data_path)
    print(labels_df.head())
    print(labels_df['insulin_dependent'].value_counts())
