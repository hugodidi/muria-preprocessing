"""
Utility functions for loading, preprocessing, training, evaluating, and saving
models for the Iris dataset.

This module is intended to be imported and used by other scripts.
"""

from typing import Tuple, Any, Dict, List, Optional, Union

import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


def load_data(filename: str) -> pd.DataFrame:
    """Load Iris CSV data and normalize species names.

    Args:
        filename: Path to CSV file containing Iris data with columns
            including 'Id' and 'Species'.

    Returns:
        DataFrame with 'Id' column removed and 'Species' values normalized
        (prefix "Iris-" removed).
    """
    df = pd.read_csv(filename)
    # ensure string operation uses literal replacement (avoid regex deprecation)
    df["Species"] = df["Species"].str.replace("Iris-", "", regex=False)
    return df.drop("Id", axis=1)


def split_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into train and test sets.

    Args:
        df: DataFrame that contains feature columns and a 'Species' column.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X = df.drop("Species", axis=1)
    y = df["Species"]
    return train_test_split(X, y, test_size=0.3, random_state=42)


def scale_features(
    X_train: Union[pd.DataFrame, np.ndarray], X_test: Union[pd.DataFrame, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """Standardize features by removing the mean and scaling to unit variance.

    Args:
        X_train: Training features.
        X_test: Test features.

    Returns:
        Tuple of (X_train_scaled, X_test_scaled) as numpy arrays.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled


def train_random_forest(
    X_train: Union[pd.DataFrame, np.ndarray], y_train: Union[pd.Series, np.ndarray]
) -> RandomForestClassifier:
    """Train a RandomForestClassifier on the provided training data.

    Args:
        X_train: Training features.
        y_train: Training labels.

    Returns:
        Trained RandomForestClassifier.
    """
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model


def train_svm(
    X_train: Union[pd.DataFrame, np.ndarray], y_train: Union[pd.Series, np.ndarray]
) -> SVC:
    """Train an SVM classifier with RBF kernel.

    Args:
        X_train: Training features.
        y_train: Training labels.

    Returns:
        Trained SVC model.
    """
    model = SVC(kernel="rbf", random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: Any,
    X_test: Union[pd.DataFrame, np.ndarray],
    y_test: Union[pd.Series, np.ndarray],
) -> Tuple[str, np.ndarray, float]:
    """Evaluate a trained model on test data.

    Args:
        model: Trained estimator with a predict method.
        X_test: Test features.
        y_test: Test labels.

    Returns:
        Tuple of (classification_report_str, confusion_matrix_array, accuracy_score).
    """
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)
    return report, cm, accuracy


def cross_validate(
    model: Any,
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    cv: int = 5,
) -> Tuple[float, float]:
    """Perform cross-validation and return mean and standard deviation of scores.

    Args:
        model: Estimator to cross-validate.
        X: Features.
        y: Labels.
        cv: Number of cross-validation folds.

    Returns:
        Tuple of (mean_score, std_score).
    """
    scores = cross_val_score(model, X, y, cv=cv)
    return float(scores.mean()), float(scores.std())


def plot_confusion_matrix(
    cm: np.ndarray, classes: List[str], filename: str = "confusion_matrix.png"
) -> None:
    """Plot and save a confusion matrix heatmap.

    Args:
        cm: Confusion matrix as a 2D numpy array.
        classes: List of class names for axis labels.
        filename: Destination filename for the saved figure.
    """
    plt.figure(figsize=(10, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes
    )
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig(filename)
    plt.close()


def plot_feature_importance(
    model: Any, feature_names: List[str], filename: str = "feature_importance.png"
) -> None:
    """Plot and save feature importances for tree-based models.

    Args:
        model: Trained model with attribute `feature_importances_`.
        feature_names: List of feature names corresponding to importance scores.
        filename: Destination filename for the saved figure.
    """
    importances = np.abs(model.feature_importances_)
    indices = np.argsort(importances)[::-1]
    plt.figure(figsize=(10, 7))
    plt.title("Feature Importances")
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(
        range(len(importances)), [feature_names[i] for i in indices], rotation=90
    )
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def save_results(
    report: str,
    accuracy: float,
    cv_mean: float,
    cv_std: float,
    filename: Optional[str] = None,
) -> None:
    """Save classification report and summary metrics to a timestamped text file.

    Args:
        report: Full classification report (string).
        accuracy: Test-set accuracy.
        cv_mean: Cross-validation mean score.
        cv_std: Cross-validation score standard deviation.
        filename: Optional explicit filename. If None, a timestamped filename is generated.

    Returns:
        None
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if filename is None:
        filename = f"classification_report_{timestamp}.txt"
    dir_path = "results/classifications"
    os.makedirs(dir_path, exist_ok=True)
    file_path = os.path.join(dir_path, filename)
    with open(file_path, "w") as f:
        f.write(f"Classification Report - Generated at {timestamp}\n\n")
        f.write(report)
        f.write(f"\nTest Accuracy: {accuracy:.4f}\n")
        f.write(f"Cross-Validation Score: {cv_mean:.4f} (+/- {cv_std:.4f})")
    print(f"Classification report saved to {file_path}")


def save_model(model: Any, filename: str = "model.pkl") -> None:
    """Persist a trained model to disk using joblib.

    Args:
        model: Trained estimator to save.
        filename: Destination filename for the persisted model.
    """
    from joblib import dump

    dump(model, filename)
    print(f"Model saved to {filename}")


def load_model(filename: str = "model.pkl") -> Any:
    """Load a persisted model from disk.

    Args:
        filename: Path to the persisted model file.

    Returns:
        The loaded model object.
    """
    from joblib import load

    return load(filename)


def create_results_directory() -> str:
    """Create and return a timestamped results directory.

    Returns:
        Directory name that was created (or already existed).
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_name = f"results/results_{timestamp}"
    os.makedirs(dir_name, exist_ok=True)
    return dir_name


def save_metadata(metadata: Dict[str, Any], filename: str = "metadata.json") -> None:
    """Save metadata dictionary to a JSON file.

    Args:
        metadata: Dictionary of metadata to persist.
        filename: Destination JSON filename.
    """
    with open(filename, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Metadata saved to {filename}")


if __name__ == "__main__":
    print("This module is intended to be imported and used in other scripts.")
