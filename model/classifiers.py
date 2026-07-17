
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb

def get_classifiers():
    """
    Returns a dictionary of initialized classifiers with default hyperparameters.
    XGBoost uses 'objective="binary:logistic"' for binary classification.

    Returns:
        dict: A dictionary where keys are classifier names and values are classifier instances.
    """
    classifiers = {
        "Logistic Regression": LogisticRegression(random_state=42, solver='liblinear', penalty='l2', C=1.0), # Removed probability=True as it's not a valid argument for LogisticRegression
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100, n_jobs=-1), # Defaults used, n_jobs=-1 for parallel processing
        "SVM (RBF)": SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42, probability=True), # Defaults used, probability=True needed for AUROC
        "XGBoost": xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', use_label_encoder=False, random_state=42, n_estimators=100, learning_rate=0.1, max_depth=3) # Defaults used, with common settings for binary classification
    }
    print("Using default hyperparameters for all classifiers.")
    return classifiers

# Example usage for testing
if __name__ == '__main__':
    classifiers = get_classifiers()
    for name, clf in classifiers.items():
        print(f"Classifier: {name}, Parameters: {clf.get_params()}")
