import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc

def plot_confusion_matrix(y_true, y_pred, path):
    """Generates and saves a confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Fraud', 'Fraud'], yticklabels=['Not Fraud', 'Fraud'])
    plt.title('Confusion Matrix')
    plt.ylabel('Actual Class')
    plt.xlabel('Predicted Class')
    plt.savefig(path)
    plt.close()
    print(f"Confusion matrix saved to {path}")

def plot_roc_curve(model, X_test, y_test, path):
    """Generates and saves an ROC curve plot."""
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.savefig(path)
    plt.close()
    print(f"ROC curve saved to {path}")

def plot_feature_importance(model, feature_names, path):
    """Generates and saves a feature importance bar chart."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_k = min(len(importances), 20) # Show top 20 features

    plt.figure(figsize=(12, 8))
    plt.title(f'Top {top_k} Feature Importances')
    sns.barplot(x=importances[indices][:top_k], y=[feature_names[i] for i in indices][:top_k])
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Feature importance plot saved to {path}")

def plot_amount_distribution(df, path):
    """Generates and saves a histogram of transaction amounts."""
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='amount', hue='isFraud', bins=50, log_scale=True, multiple='stack')
    plt.title('Transaction Amount Distribution (Log Scale)')
    plt.xlabel('Amount')
    plt.ylabel('Frequency')
    plt.savefig(path)
    plt.close()
    print(f"Amount distribution plot saved to {path}")
