from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

def print_classification_report(y_true, y_pred):
    """Prints a standard classification report and accuracy."""
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=['Not Fraud', 'Fraud']))
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}\n")
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
