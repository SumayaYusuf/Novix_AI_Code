
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def train_model(X_train: pd.DataFrame, y_train: pd.Series, classifier_instance) -> Pipeline:
    """
    Trains a given classifier with StandardScaler preprocessing.

    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.
        classifier_instance: An initialized scikit-learn compatible classifier.

    Returns:
        sklearn.pipeline.Pipeline: A fitted pipeline containing the StandardScaler and the classifier.
    """
    print(f"Training model: {classifier_instance.__class__.__name__}")

    # Create a pipeline with StandardScaler and the classifier
    model_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", classifier_instance)
    ])

    # Fit the pipeline on the training data
    model_pipeline.fit(X_train, y_train)

    print("Model training complete.")
    return model_pipeline

def predict_model(model_pipeline: Pipeline, X_test: pd.DataFrame):
    """
    Makes predictions using a fitted model pipeline.

    Args:
        model_pipeline (sklearn.pipeline.Pipeline): A fitted model pipeline.
        X_test (pd.DataFrame): Test features.

    Returns:
        tuple: (y_pred (np.ndarray), y_proba (np.ndarray))
               Predicted class labels and predicted probabilities for the positive class.
    """
    y_pred = model_pipeline.predict(X_test)
    
    # Check if the classifier has predict_proba (e.g., SVM with probability=False won't)
    if hasattr(model_pipeline.named_steps["classifier"], "predict_proba"):
        y_proba = model_pipeline.predict_proba(X_test)[:, 1]
    else:
        y_proba = np.array([np.nan] * len(X_test)) # Return NaNs if probabilities are not available
        print("Warning: Classifier does not support predict_proba. AUROC will be NaN.")

    return y_pred, y_proba

# Example usage for testing
if __name__ == '__main__':
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    
    # Create dummy data
    X_dummy = pd.DataFrame(np.random.rand(100, 10), columns=[f'feature_{i}' for i in range(10)])
    y_dummy = pd.Series(np.random.randint(0, 2, 100))

    X_train_dummy, X_test_dummy, y_train_dummy, y_test_dummy = train_test_split(
        X_dummy, y_dummy, test_size=0.2, random_state=42, stratify=y_dummy
    )

    # Get a dummy classifier
    clf_instance = LogisticRegression(random_state=42, solver='liblinear', probability=True)

    # Train the model
    fitted_pipeline = train_model(X_train_dummy, y_train_dummy, clf_instance)

    # Make predictions
    predictions, probabilities = predict_model(fitted_pipeline, X_test_dummy)

    print("\nPredictions (first 5):", predictions[:5])
    print("Probabilities (first 5):", probabilities[:5])

    # Test without probability support (e.g., SVC without probability=True)
    from sklearn.svm import SVC
    clf_no_proba = SVC(kernel='linear', random_state=42)
    fitted_pipeline_no_proba = train_model(X_train_dummy, y_train_dummy, clf_no_proba)
    predictions_no_proba, probabilities_no_proba = predict_model(fitted_pipeline_no_proba, X_test_dummy)
    print("\nPredictions (no proba, first 5):", predictions_no_proba[:5])
    print("Probabilities (no proba, first 5):", probabilities_no_proba[:5])

