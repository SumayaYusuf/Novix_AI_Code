
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import json
import os
import warnings

# Suppress UserWarning from XGBoost about feature names
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")

RESULTS_PATH = "/workplace/project/classification_results.json"

def calculate_metrics(y_true, y_pred, y_proba, prefix=""):
    """
    Calculates a set of common classification metrics.
    """
    metrics = {}
    metrics[f"{prefix}accuracy"] = accuracy_score(y_true, y_pred)
    metrics[f"{prefix}f1_macro"] = f1_score(y_true, y_pred, average="macro")
    metrics[f"{prefix}confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    
    # AUROC requires at least two classes present in the true labels
    if len(np.unique(y_true)) > 1 and y_proba is not None:
        metrics[f"{prefix}auroc"] = roc_auc_score(y_true, y_proba)
    else:
        metrics[f"{prefix}auroc"] = np.nan

    # classification_report provides precision, recall, f1-score for each class
    # Output as dict to easily serialize to JSON
    metrics[f"{prefix}classification_report"] = classification_report(y_true, y_pred, output_dict=True)

    return metrics


def run_classification_experiment(
    X_train, y_train, X_test, y_test,
    model_name, classifier_instance, 
    test_person_ids, insulin_dependent_test_status
):
    """
    Runs a single classification experiment with preprocessing pipeline and evaluates performance.
    Includes overall and insulin-dependent subgroup metrics.
    """
    print(f"  -> Running experiment with {model_name}")

    # Create a pipeline with imputation, scaling, and the classifier
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("classifier", classifier_instance)
    ])

    # Train the model
    pipeline.fit(X_train, y_train)

    # Make predictions on the test set
    y_pred = pipeline.predict(X_test)
    y_proba = None
    if hasattr(classifier_instance, "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]

    # Calculate overall metrics
    overall_results = calculate_metrics(y_test, y_pred, y_proba, prefix="overall_")
    results = {
        "model_config": model_name,
        "overall_metrics": overall_results
    }

    # --- Insulin-Dependent Subgroup Analysis ---
    # Filter actual y_test and y_pred/y_proba using these indices
    # Ensure test_person_ids and insulin_dependent_test_status are pandas Series with aligned index to y_test (or X_test)
    
    # Need to get the indices from the insulin_dependent_test_status that are present in the current y_test index
    # Since y_test.index might be different from the original all_insulin_dependent_status index after train_test_split
    # The person_ids_test and insulin_dependent_test_status passed into this function are already correctly split and indexed

    insulin_indices_in_test_set = insulin_dependent_test_status[insulin_dependent_test_status == 1].index

    y_test_insulin = y_test.loc[insulin_indices_in_test_set] if isinstance(y_test, pd.Series) else pd.Series(y_test, index=test_person_ids.index).loc[insulin_indices_in_test_set]
    y_pred_insulin = pd.Series(y_pred, index=y_test.index).loc[insulin_indices_in_test_set]
    y_proba_insulin = pd.Series(y_proba, index=y_test.index).loc[insulin_indices_in_test_set] if y_proba is not None else None


    if len(y_test_insulin) > 0: # Only calculate if there are insulin-dependent participants in test set
        insulin_subgroup_metrics = calculate_metrics(y_test_insulin, y_pred_insulin, y_proba_insulin, prefix="insulin_subgroup_")
        insulin_subgroup_metrics["insulin_subgroup_n_participants"] = len(y_test_insulin)
        results["insulin_subgroup_metrics"] = insulin_subgroup_metrics
    else:
        results["insulin_subgroup_metrics"] = {"note": "No insulin-dependent participants in the test set."}
    
    return results


def run_ablation_study(X_full, y_full, all_person_ids, all_insulin_dependent_status):
    """
    Orchestrates the ablation study, training various models on different feature subsets.
    """
    print("\n--- Starting Ablation Study ---")

    # Debugging print statements for train_test_split inputs
    print(f"Debug: X_full type: {type(X_full)}, shape: {X_full.shape}, index type: {type(X_full.index)}")
    print(f"Debug: y_full type: {type(y_full)}, shape: {y_full.shape}, index type: {type(y_full.index)}")
    print(f"Debug: all_person_ids type: {type(all_person_ids)}, shape: {all_person_ids.shape}, index type: {type(all_person_ids.index)}")
    print(f"Debug: all_insulin_dependent_status type: {type(all_insulin_dependent_status)}, shape: {all_insulin_dependent_status.shape}, index type: {type(all_insulin_dependent_status.index)}")
    print(f"Debug: Are all indices equal? X_full.index == y_full.index: {X_full.index.equals(y_full.index)}")
    print(f"Debug: Are all indices equal? X_full.index == all_person_ids.index: {X_full.index.equals(all_person_ids.index)}")
    print(f"Debug: Are all indices equal? X_full.index == all_insulin_dependent_status.index: {X_full.index.equals(all_insulin_dependent_status.index)}")

    # Stratified 80/20 train-test split for features and labels only
    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y_full,
        test_size=0.2, random_state=42, stratify=y_full
    )

    # Derive person_ids and insulin_dependent status for train and test sets from the split indices
    person_ids_train = all_person_ids.loc[X_train.index]
    person_ids_test = all_person_ids.loc[X_test.index]
    insulin_status_train = all_insulin_dependent_status.loc[X_train.index]
    insulin_status_test = all_insulin_dependent_status.loc[X_test.index]

    print(f"Train set size: {len(X_train)}, Test set size: {len(X_test)}")
    print(f"Train class distribution:\n{y_train.value_counts(normalize=True).round(3)}")
    print(f"Test class distribution:\n{y_test.value_counts(normalize=True).round(3)}")

    # Define classifiers to be used
    classifiers = {
        "Logistic Regression": LogisticRegression(random_state=42, solver="liblinear", penalty="l2", C=1.0,  max_iter=1000, probability=True),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100, n_jobs=-1),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42, probability=True),
        "XGBoost": XGBClassifier(objective="binary:logistic", eval_metric="logloss", use_label_encoder=False, random_state=42, n_estimators=100)
    }

    # Define modality feature sets based on column prefixes
    # This assumes consistent naming conventions from data_loader.py
    modality_feature_sets = {
        "wearable": [col for col in X_full.columns if any(prefix in col for prefix in ["heart_rate", "oxygen_saturation", "respiratory_rate", "stress", "sleep", "physical_activity"])],
        "cgm": [col for col in X_full.columns if any(prefix in col for prefix in ["glucose", "GMI", "MAGE", "CONGA"])], # GMI, MAGE are examples from Glucose360
        "clinical": [col for col in X_full.columns if any(prefix in col for prefix in ["omop", "age", "demog"])], # omop_, age, demog_ for clinical features
    }
    # Filter out empty feature sets if a modality has no features (e.g., if parsing failed completely)
    modality_feature_sets = {mod: features for mod, features in modality_feature_sets.items() if features}

    print("\n--- Feature Sets for Ablation ---")
    for mod, feats in modality_feature_sets.items():
        print(f"{mod}: {len(feats)} features (e.g., {feats[:3]}...)")

    experiment_configs = {
        "Full Multimodal": ["wearable", "cgm", "clinical"],
        "Clinical-Only Baseline": ["clinical"],
        "Wearable-Only": ["wearable"],
        "CGM-Only": ["cgm"],
        "Clinical-Only": ["clinical"], # Duplicate for clarity as baseline is also clinical-only
        "Wearable+CGM": ["wearable", "cgm"],
        "Wearable+Clinical": ["wearable", "clinical"],
        "CGM+Clinical": ["cgm", "clinical"]
    }
    
    all_results = {}

    for classifier_name, classifier_instance in classifiers.items():
        all_results[classifier_name] = {}
        print(f"\n--- Running experiments with {classifier_name} ---")

        for config_name, modalities_to_use in experiment_configs.items():
            selected_features = []
            for mod in modalities_to_use:
                if mod in modality_feature_sets:
                    selected_features.extend(modality_feature_sets[mod])
            
            if not selected_features: # Skip if no features for this config
                print(f"  Skipping {config_name} for {classifier_name}: No features selected.")
                all_results[classifier_name][config_name] = {"error": "No features selected for this configuration."}
                continue

            # Create feature subsets for train and test
            X_train_subset = X_train[selected_features]
            X_test_subset = X_test[selected_features]

            # Ensure the classifier instance is fresh for each run if its state changes (e.g., LogisticRegression C param)
            # For sklearn, it is generally safe to re-use the instance within a Pipeline unless it is modified.
            # However, for safety and clarity in a loop, a new instance is sometimes preferred or a .set_params()
            # For this simple ablation, re-initializing from the dict is sufficient.
            fresh_classifier_instance = classifiers[classifier_name]

            try:
                results = run_classification_experiment(
                    X_train_subset, y_train, X_test_subset, y_test,
                    f"{classifier_name} - {config_name}",
                    fresh_classifier_instance,
                    person_ids_test, insulin_status_test
                )
                all_results[classifier_name][config_name] = results
                metrics_summary = f"Acc: {results["overall_metrics"]["overall_accuracy"]:.3f}, F1: {results["overall_metrics"]["overall_f1_macro"]:.3f}"
                if not np.isnan(results["overall_metrics"]["overall_auroc"]):
                    metrics_summary += f", AUROC: {results["overall_metrics"]["overall_auroc"]:.3f}"
                print(f"    {metrics_summary}")
            except Exception as e:
                print(f"    ERROR in {config_name} for {classifier_name}: {e}")
                all_results[classifier_name][config_name] = {"error": str(e)}

    # Save all results to a JSON file
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=4)

    print(f"\nAll ablation study results saved to {RESULTS_PATH}")

    # Provide one consolidated feature table (conceptual, derived from modality_feature_sets)
    print("\n--- Consolidated Feature Table --- ")
    for mod, feats in modality_feature_sets.items():
        print(f"\n{mod.upper()} Features ({len(feats)} total):")
        for i, f in enumerate(feats):
            print(f"  - {f}")
            if i >= 4 and len(feats) > 5: # Limit printout for brevity
                print(f"  ... ({len(feats) - i - 1} more)")
                break


# Main execution for testing (optional, usually run via another script)
if __name__ == "__main__":
    print("Running model_training_evaluation.py in standalone mode for testing...")
    # Create dummy data for testing this script directly
    num_samples_dummy = 100
    dummy_person_ids = pd.Series([f"P{i}" for i in range(num_samples_dummy)])
    dummy_insulin_status = pd.Series(np.random.randint(0, 2, num_samples_dummy), index=dummy_person_ids)
    # Ensure some insulin-dependent in dummy
    dummy_insulin_status.iloc[:5] = 1 

    dummy_X = pd.DataFrame(np.random.rand(num_samples_dummy, 10), columns=[
        f"wearable_feat_{i}" for i in range(3)] + 
        [f"cgm_feat_{i}" for i in range(3)] + 
        [f"clinical_feat_{i}" for i in range(4)]
    )
    dummy_y = pd.Series(np.random.randint(0, 2, num_samples_dummy))
    # Ensure some class 1
    dummy_y.iloc[::10] = 1

    run_ablation_study(dummy_X, dummy_y, dummy_person_ids, dummy_insulin_status)
    print("\nStandalone model training and evaluation test complete.")
