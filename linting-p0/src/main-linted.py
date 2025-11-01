import os
import iris_functions as iris


def main():
    """
    Main function to execute the Iris flower classification pipeline.
    It loads the dataset, preprocesses the data, trains models, evaluates them,
    and saves the results and metadata.
    """

    # Determine key directories and the dataset path
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
    DATA_PATH = os.path.join(ROOT_DIR, "data", "iris.csv")

    PATHS = [DATA_PATH, ROOT_DIR, CURRENT_DIR]

    # Print paths for debugging / verification
    print(path+"\n" for path in PATHS)

    print("Starting Iris flower classification...")

    # Create a directory to store results (plots, models, reports)
    results_dir = iris.create_results_directory()

    # Load the dataset from CSV into a DataFrame
    df = iris.load_data(DATA_PATH)

    # Show dataset dimensions for quick sanity check
    print(f"Dataset shape: {df.shape}")

    # Split into training and test sets
    X_train, X_test, y_train, y_test = iris.split_data(df)
    # Scale numeric features using StandardScaler (or configured scaler)
    X_train_scaled, X_test_scaled = iris.scale_features(X_train, X_test)
    # Train two models: Random Forest and SVM
    rf_model = iris.train_random_forest(X_train_scaled, y_train)
    svm_model = iris.train_svm(X_train_scaled, y_train)

    # Evaluate each model: report, confusion matrix, accuracy, and cross-validation
    for name, model in [("Random Forest", rf_model), ("SVM", svm_model)]:
        print(f"\nEvaluating {name} model:")
        # Get classification report, confusion matrix and accuracy on test set
        report, cm, accuracy = iris.evaluate_model(model, X_test_scaled, y_test)
        # Perform cross-validation on the training set to estimate generalization
        cv_mean, cv_std = iris.cross_validate(model, X_train_scaled, y_train)

        # Save a confusion matrix plot to results directory
        iris.plot_confusion_matrix(
            cm,
            classes=df["Species"].unique(),
            filename=f"{results_dir}/{name.lower()}_confusion_matrix.png",
        )
        # If the model exposes feature importances (e.g., Random Forest), plot them
        if hasattr(model, "feature_importances_"):
            iris.plot_feature_importance(
                model,
                df.drop("Species", axis=1).columns,
                filename=f"{results_dir}/{name.lower()}_feature_importance.png",
            )
        # Save textual/numeric results and metrics
        iris.save_results(report, accuracy, cv_mean, cv_std)
        # Persist the trained model to disk for later use
        iris.save_model(model, filename=f"{results_dir}/{name.lower()}_model.pkl")

    # Prepare pipeline metadata (timestamp, dataset, models, preprocessing, metrics)
    metadata = {
        "date": iris.datetime.now().isoformat(),
        "dataset": "iris.csv",
        "models": ["Random Forest", "SVM"],
        "preprocessing": ["StandardScaler"],
        "evaluation_metrics": [
            "accuracy",
            "classification_report",
            "confusion_matrix",
            "cross_validation",
        ],
    }
    # Save metadata to results directory
    iris.save_metadata(metadata, filename=f"{results_dir}/metadata.json")

    print("Classification completed. Check the output files for results.")


if __name__ == "__main__":
    main()
