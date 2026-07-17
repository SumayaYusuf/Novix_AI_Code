
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

def evaluate_model(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    label_map: dict = {0: "Non-Diabetic", 1: "Diabetic"},
    subgroup_indices: pd.Series = None,
    subgroup_name: str = None
) -> dict:
    """
    Evaluates a binary classification model and returns a dictionary of metrics.
    Can also report metrics for a specified subgroup.

    Args:
        y_true (pd.Series): True labels.
        y_pred (np.ndarray): Predicted class labels.
        y_proba (np.ndarray): Predicted probabilities for the positive class.
        label_map (dict): A dictionary mapping numerical labels to human-readable names.
        subgroup_indices (pd.Series): Boolean Series indicating subgroup membership (True for subgroup members).
        subgroup_name (str): Name of the subgroup for reporting purposes.

    Returns:
        dict: A dictionary containing accuracy, macro F1, AUROC, confusion matrix, and classification report.
              If a subgroup is provided, also includes subgroup-specific metrics.
    """
    results = {}

    # Overall Metrics
    results["overall"] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "auroc": roc_auc_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else np.nan,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(), # Convert to list for JSON serialization
        "classification_report": classification_report(y_true, y_pred, output_dict=True, target_names=list(label_map.values()))
    }

    print(f"\nOverall Results:")
    print(f"  Accuracy: {results['overall']['accuracy']:.4f}")
    print(f"  Macro F1: {results['overall']['macro_f1']:.4f}")
    print(f"  AUROC: {results['overall']['auroc']:.4f}")
    print(f"  Confusion Matrix:\n{results['overall']['confusion_matrix']}")

    # Subgroup Metrics (e.g., insulin_dependent)
    if subgroup_indices is not None and subgroup_name is not None:
        y_true_subgroup = y_true[subgroup_indices]
        y_pred_subgroup = y_pred[subgroup_indices]
        y_proba_subgroup = y_proba[subgroup_indices]

        if len(y_true_subgroup) == 0:
            print(f"\nWARNING: No participants found in the \'{subgroup_name}\' subgroup.")
            results[subgroup_name] = {"message": f"No participants in {subgroup_name} subgroup.", "count": 0}
        elif len(np.unique(y_true_subgroup)) < 2:
            print(f"\nWARNING: Only one class present in \'{subgroup_name}\' subgroup (n={len(y_true_subgroup)}). Cannot compute full metrics.")
            results[subgroup_name] = {
                "count": len(y_true_subgroup),
                "accuracy": accuracy_score(y_true_subgroup, y_pred_subgroup),
                "confusion_matrix": confusion_matrix(y_true_subgroup, y_pred_subgroup).tolist(),
                "message": f"Only one class in {subgroup_name} (n={len(y_true_subgroup)}). AUROC/Macro F1 not computed."
            }
        else:
            results[subgroup_name] = {
                "count": len(y_true_subgroup),
                "accuracy": accuracy_score(y_true_subgroup, y_pred_subgroup),
                "macro_f1": f1_score(y_true_subgroup, y_pred_subgroup, average="macro"),
                "auroc": roc_auc_score(y_true_subgroup, y_proba_subgroup),
                "confusion_matrix": confusion_matrix(y_true_subgroup, y_pred_subgroup).tolist(),
                "classification_report": classification_report(y_true_subgroup, y_pred_subgroup, output_dict=True, target_names=list(label_map.values()))
            }
            print(f"\n{subgroup_name} Subgroup Results (n={len(y_true_subgroup)}):")
            print(f"  Accuracy: {results[subgroup_name]['accuracy']:.4f}")
            print(f"  Macro F1: {results[subgroup_name]['macro_f1']:.4f}")
            print(f"  AUROC: {results[subgroup_name]['auroc']:.4f}")
            print(f"  Confusion Matrix:\n{results[subgroup_name]['confusion_matrix']}")
            print("  Small-n caveat: Metrics for this subgroup are based on a very small sample size and may not be reliable.")

    return results

# Example usage for testing
if __name__ == '__main__':
    # Generate some dummy data
    np.random.seed(42)
    y_true_overall = pd.Series(np.random.randint(0, 2, 100), index=[f"P{i}" for i in range(100)])
    y_pred_overall = np.random.randint(0, 2, 100)
    y_proba_overall = np.random.rand(100)

    # Simulate an insulin-dependent subgroup
    insulin_dependent_indices = pd.Series(np.zeros(100, dtype=bool), index=[f"P{i}" for i in range(100)])
    insulin_dependent_indices.iloc[y_true_overall[y_true_overall == 1].sample(n=min(6, len(y_true_overall[y_true_overall == 1])), random_state=42).index] = True

    print(f"Total samples: {len(y_true_overall)}")
    print(f"Insulin-dependent subgroup size: {insulin_dependent_indices.sum()}")

    # Evaluate
    metrics = evaluate_model(
        y_true_overall,
        y_pred_overall,
        y_proba_overall,
        subgroup_indices=insulin_dependent_indices,
        subgroup_name="insulin_dependent_subgroup"
    )

    print("\nFull metrics dictionary:")
    print(metrics)
