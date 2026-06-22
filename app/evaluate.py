from sklearn.metrics import accuracy_score, classification_report


def evaluate_model(model, X_test, y_test, config):
    """
    Evaluate the trained model and save results to a log file.
    """
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:\n")
    print(report)

    log_path = config["output"]["log_path"]

    with open(log_path, "w") as file:
        file.write(f"Accuracy: {accuracy:.4f}\n\n")
        file.write(report)

    return accuracy