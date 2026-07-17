
import pandas as pd
import json
import numpy as np
import os
from datetime import datetime, timedelta

def extract_wearable_features(json_file_path, signal_type):
    """
    Extracts statistical features from a single wearable activity monitor signal JSON file.
    Adapted to handle Garmin Vivosmart 5 JSON structures for different signals.

    Args:
        json_file_path (str): Path to the Garmin JSON file.
        signal_type (str): The type of signal (e.g., 'heart_rate', 'oxygen_saturation').

    Returns:
        dict: A dictionary of extracted features, or None if file cannot be processed.
    """
    try:
        with open(json_file_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        # print(f"File not found: {json_file_path}")
        return None
    except json.JSONDecodeError:
        print(f"Error decoding JSON from: {json_file_path}")
        return None

    values = []
    timestamps = []

    # Adapt parsing logic based on signal_type and expected JSON structure
    if signal_type == 'heart_rate':
        signal_data = data.get("heartRateValues")
        if isinstance(signal_data, list):
            for entry in signal_data:
                if 'value' in entry and 'timestamp' in entry:
                    values.append(entry['value'])
                    timestamps.append(entry['timestamp'])
    elif signal_type == 'oxygen_saturation':
        signal_data = data.get("oxygenSaturationValues")
        if isinstance(signal_data, list):
            for entry in signal_data:
                if 'value' in entry and 'timestamp' in entry:
                    values.append(entry['value'])
                    timestamps.append(entry['timestamp'])
    elif signal_type == 'respiratory_rate':
        signal_data = data.get("respirationRateValues") # Assuming this key based on common Garmin data
        if isinstance(signal_data, list):
            for entry in signal_data:
                if 'value' in entry and 'timestamp' in entry:
                    values.append(entry['value'])
                    timestamps.append(entry['timestamp'])
    elif signal_type == 'stress':
        signal_data = data.get("stressValues")
        if isinstance(signal_data, list):
            for entry in signal_data:
                if 'value' in entry and 'timestamp' in entry:
                    values.append(entry['value'])
                    timestamps.append(entry['timestamp'])
    elif signal_type == 'sleep':
        # Sleep data is often more complex, summarizing stages. For simplicity, we'll try to get overall sleep score or duration if available directly.
        # This might need deeper parsing depending on exact structure, but let's look for a primary score.
        signal_data = data.get("sleepScores") # Example, could be other keys like 'sleepStages'
        if isinstance(signal_data, list) and signal_data: # If it's a list of scores
             for entry in signal_data:
                if 'overallScore' in entry and 'startTime' in entry: # Assuming an overall score
                    values.append(entry['overallScore'])
                    timestamps.append(entry['startTime'])
        elif isinstance(data, dict) and 'sleepScores' in data and isinstance(data['sleepScores'], dict) and 'overallScore' in data['sleepScores']:
            values.append(data['sleepScores']['overallScore'])
            timestamps.append(data.get('startTime') or data.get('calendarDate'))
        elif isinstance(data, dict) and 'dailySleep' in data and isinstance(data['dailySleep'], list) and data['dailySleep']:
            # Try to get total sleep duration if available
            for entry in data['dailySleep']:
                if 'sleepDurationInSeconds' in entry:
                    values.append(entry['sleepDurationInSeconds'])
                    timestamps.append(entry['startTime'])


    elif signal_type == 'physical_activity':
        # This JSON typically contains aggregated activity summaries or daily steps
        # Look for 'steps' or 'activeTimeInSeconds' in the root or a 'summary' object
        if 'steps' in data:
            values.append(data['steps'])
            if 'calendarDate' in data: # Use date as timestamp for single-value summaries
                timestamps.append(data['calendarDate'] + 'T00:00:00.000Z') # Add time for parsing
        elif 'activeTimeInSeconds' in data:
            values.append(data['activeTimeInSeconds'])
            if 'calendarDate' in data: # Use date as timestamp for single-value summaries
                timestamps.append(data['calendarDate'] + 'T00:00:00.000Z')
        elif 'samples' in data and isinstance(data['samples'], list): # If it's a time-series of activity
            for entry in data['samples']:
                if 'steps' in entry and 'startTime' in entry:
                    values.append(entry['steps'])
                    timestamps.append(entry['startTime'])

    elif signal_type == 'physical_activity_calorie':
        # This JSON should contain calorie data
        if 'totalCalories' in data:
            values.append(data['totalCalories'])
            if 'calendarDate' in data:
                timestamps.append(data['calendarDate'] + 'T00:00:00.000Z')
        elif 'samples' in data and isinstance(data['samples'], list): # If it's a time-series of calories
            for entry in data['samples']:
                if 'calories' in entry and 'startTime' in entry:
                    values.append(entry['calories'])
                    timestamps.append(entry['startTime'])

    if not values:
        # print(f"No numeric values found for signal_type \'{signal_type}\' in {json_file_path}")
        return {
            f"wearable_{signal_type}_mean": np.nan,
            f"wearable_{signal_type}_std": np.nan,
            f"wearable_{signal_type}_min": np.nan,
            f"wearable_{signal_type}_max": np.nan,
            f"wearable_{signal_type}_p25": np.nan,
            f"wearable_{signal_type}_p50": np.nan,
            f"wearable_{signal_type}_p75": np.nan,
            f"wearable_{signal_type}_count": 0,
            f"wearable_{signal_type}_duration_hours": np.nan,
        }

    signal_array = np.array(values, dtype=float)

    features = {
        f"wearable_{signal_type}_mean": np.mean(signal_array),
        f"wearable_{signal_type}_std": np.std(signal_array),
        f"wearable_{signal_type}_min": np.min(signal_array),
        f"wearable_{signal_type}_max": np.max(signal_array),
        f"wearable_{signal_type}_p25": np.percentile(signal_array, 25),
        f"wearable_{signal_type}_p50": np.percentile(signal_array, 50),
        f"wearable_{signal_type}_p75": np.percentile(signal_array, 75),
        f"wearable_{signal_type}_count": len(signal_array),
    }

    # Calculate duration if timestamps are available and valid
    if timestamps and len(timestamps) > 1:
        try:
            # Convert timestamps (assume ISO format string with 'Z' for UTC or similar)
            dt_timestamps = []
            for ts in timestamps:
                try:
                    if isinstance(ts, int): # milliseconds epoch
                        dt_timestamps.append(datetime.fromtimestamp(ts / 1000))
                    else: # string format, try ISO 8601
                        dt_timestamps.append(datetime.fromisoformat(ts.replace("Z", "+00:00")))
                except ValueError: # Handle cases where fromisoformat fails, try other common formats
                    try: # e.g., 'YYYY-MM-DD HH:MM:SS'
                        dt_timestamps.append(datetime.strptime(ts, '%Y-%m-%d %H:%M:%S'))
                    except ValueError: # e.g., 'YYYY-MM-DD'
                        dt_timestamps.append(datetime.strptime(ts, '%Y-%m-%d'))

            if dt_timestamps:
                # Ensure timestamps are sorted, as duration depends on min/max
                dt_timestamps.sort()
                duration = dt_timestamps[-1] - dt_timestamps[0]
                features[f"wearable_{signal_type}_duration_hours"] = duration.total_seconds() / 3600
            else:
                features[f"wearable_{signal_type}_duration_hours"] = np.nan
        except Exception as e:
            # print(f"Could not parse timestamps for duration in {json_file_path}: {e}")
            features[f"wearable_{signal_type}_duration_hours"] = np.nan
    else:
        features[f"wearable_{signal_type}_duration_hours"] = np.nan

    return features

def extract_all_wearable_features(person_ids, data_root_path, output_data_path):
    """
    Extracts features for all specified wearable signals for all participants.

    Args:
        person_ids (list): List of participant person_ids.
        data_root_path (str): Root path to wearable_activity_monitor directory.
        output_data_path (str): Path where processed data should be stored (for temp files or output).

    Returns:
        pd.DataFrame: DataFrame containing all wearable features per participant.
    """
    all_wearable_features = []

    wearable_signals = {
        'heart_rate': '_heartrate.json',
        'oxygen_saturation': '_oxygensaturation.json',
        'respiratory_rate': '_respiratoryrate.json',
        'stress': '_stress.json',
        'sleep': '_sleep.json',
        'physical_activity': '_activity.json',
        'physical_activity_calorie': '_calorie.json'
    }

    for person_id in person_ids:
        person_features = {'person_id': person_id}
        for signal_type, file_suffix in wearable_signals.items():
            # Construct the path based on the structure: {modality}/garmin_vivosmart5/{person_id}/{person_id}_{signal}.json
            modality_dir_name = signal_type # e.g., 'heart_rate'
            json_file_name = f"{person_id}{file_suffix}"
            json_file_path = os.path.join(
                data_root_path,
                modality_dir_name,
                "garmin_vivosmart5", # This is a fixed sub-directory as per problem description
                str(person_id),
                json_file_name
            )

            features = extract_wearable_features(json_file_path, signal_type)
            if features:
                person_features.update(features)
            else:
                # If file is missing or parsing failed, add NaN features explicitly
                # This ensures consistent columns across all participants
                dummy_features = {
                    f"wearable_{signal_type}_mean": np.nan,
                    f"wearable_{signal_type}_std": np.nan,
                    f"wearable_{signal_type}_min": np.nan,
                    f"wearable_{signal_type}_max": np.nan,
                    f"wearable_{signal_type}_p25": np.nan,
                    f"wearable_{signal_type}_p50": np.nan,
                    f"wearable_{signal_type}_p75": np.nan,
                    f"wearable_{signal_type}_count": 0,
                    f"wearable_{signal_type}_duration_hours": np.nan,
                }
                person_features.update(dummy_features)

        all_wearable_features.append(person_features)

    df_wearable_features = pd.DataFrame(all_wearable_features)
    print(f"Extracted wearable features for {len(df_wearable_features)} participants. Shape: {df_wearable_features.shape}")
    return df_wearable_features

# Example usage for testing (will be called from run_training_testing.py)
if __name__ == '__main__':
    # Use a dummy data path and participant ID for local testing
    # In the main script, actual paths will be used.
    dummy_data_root = "/workplace/dataset_candidate/wearable_activity_monitor"
    dummy_output_path = "/workplace/project/data"
    dummy_person_ids = [1029, 1042] # Use a couple of real person_ids for testing

    # Create a dummy JSON file for testing if needed, or rely on existing ones
    # For real run, files are assumed to exist.

    # Test heart rate extraction
    # hr_file_path = os.path.join(dummy_data_root, 'heart_rate', 'garmin_vivosmart5', '1029', '1029_heartrate.json')
    # hr_feats = extract_wearable_features(hr_file_path, 'heart_rate')
    # if hr_feats: print("\nSingle HR Features:", hr_feats)

    df_all_wearable = extract_all_wearable_features(dummy_person_ids, dummy_data_root, dummy_output_path)
    print("\nAll Wearable Features (first 5 rows):\n", df_all_wearable.head())
    print("\nNaNs in Wearable Features:\n", df_all_wearable.isnull().sum().sort_values(ascending=False).head(10))
