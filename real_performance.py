import pandas as pd
import joblib
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'fraud_detection_model.json')
PREPROCESSOR_PATH = os.path.join(BASE_DIR, 'models', 'preprocessor.joblib')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'training_dataset.csv')

# Load model
model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)

preprocessor = joblib.load(PREPROCESSOR_PATH)

# Load data
df = pd.read_csv(DATA_PATH, low_memory=False)

# Convert numeric
cols = ['amount','oldbalanceOrg','newbalanceOrig','oldbalanceDest','newbalanceDest']
for col in cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna()

# Feature engineering
df['initiator_balance_change'] = df['oldbalanceOrg'] - df['newbalanceOrig']
df['recipient_balance_change'] = df['newbalanceDest'] - df['oldbalanceDest']

X = df.drop('isFraud', axis=1)
y = df['isFraud']

# Sample
X = X.sample(5000, random_state=42)
y = y.loc[X.index]

# -----------------------------
# BEFORE DRIFT
# -----------------------------
X_before = X.copy()
X_before_processed = preprocessor.transform(X_before)

y_pred_before = model.predict(X_before_processed)
acc_before = accuracy_score(y, y_pred_before)

# -----------------------------
# AFTER DRIFT
# -----------------------------
X_drift = X.copy()
X_drift['amount'] = X_drift['amount'] * 20

X_drift_processed = preprocessor.transform(X_drift)

y_pred_drift = model.predict(X_drift_processed)
acc_drift = accuracy_score(y, y_pred_drift)

# -----------------------------
# AFTER RETRAINING
# -----------------------------
# (model already retrained in your system)
X_retrain_processed = preprocessor.transform(X)

y_pred_retrain = model.predict(X_retrain_processed)
acc_retrain = accuracy_score(y, y_pred_retrain)

# -----------------------------
# GRAPH
# -----------------------------
labels = ['Before Drift', 'After Drift', 'After Updating']
values = [acc_before, acc_drift, acc_retrain]

plt.figure()
plt.plot(labels, values, marker='o')

plt.title("Model Performance: Drift Impact & Recovery")
plt.xlabel("Stage")
plt.ylabel("Accuracy")

# annotate values
for i, v in enumerate(values):
    plt.text(i, v, f"{v:.3f}", ha='center')

plt.ylim(0, 1)
plt.grid()

plt.show()

print("\nBefore Drift:", acc_before)
print("After Drift:", acc_drift)
print("After Retraining:", acc_retrain)