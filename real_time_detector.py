import redis
import joblib
import pandas as pd
import json
import os
import xgboost as xgb
from collections import deque
import subprocess
import time  # ✅ added

from scripts.feature_engineering import create_real_time_features
from scripts.drift_detection import DataDriftDetector
from scripts.explanation import RealTimeExplainer



import matplotlib.pyplot as plt





REDIS_HOST = 'localhost'
REDIS_PORT = 6379
REDIS_CHANNEL = 'transactions'

PREDICTION_THRESHOLD = 0.5

WINDOW_SIZE = 50
BUFFER_SIZE = 5000
MIN_RETRAIN_SIZE = 150

P_VALUE_THRESHOLD = 0.05


feature_window = deque(maxlen=WINDOW_SIZE)
recent_transactions = deque(maxlen=BUFFER_SIZE)

tx_counter = 0


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, 'models', 'fraud_detection_model.json')
PREPROCESSOR_PATH = os.path.join(BASE_DIR, 'models', 'preprocessor.joblib')
TRAINING_DATA_PATH = os.path.join(BASE_DIR, 'data', 'training_dataset.csv')


def load_artifacts():

    if not all([os.path.exists(p) for p in [MODEL_PATH, PREPROCESSOR_PATH, TRAINING_DATA_PATH]]):
        print("❌ Error: Model, preprocessor, or training data not found.")
        return None, None, None

    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    reference_df = pd.read_csv(TRAINING_DATA_PATH).sample(100000)

    reference_features = reference_df[
        [
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest"
        ]
    ]

    drift_detector = DataDriftDetector(
        reference_features,
        p_value_threshold=P_VALUE_THRESHOLD
    )

    print("✅ Model & Drift Detector Loaded Successfully.")

    return model, preprocessor, drift_detector


# ✅ UPDATED FUNCTION (takes redis instance)
def retrain_model(r):

    print("\n⚠ DATA DRIFT DETECTED")

    if len(recent_transactions) < MIN_RETRAIN_SIZE:

        print(
            f"Not enough new data for retraining "
            f"({len(recent_transactions)}/{MIN_RETRAIN_SIZE})"
        )

        return

    try:

        # 🔄 SET STATUS: RETRAINING
        r.set("latest_drift_status", json.dumps({
            "status": "RETRAINING MODEL 🔄"
        }))

        new_data = pd.DataFrame(list(recent_transactions))

        print(
            f"Appending {len(new_data)} new transactions "
            f"to training dataset"
        )

        new_data.to_csv(
            TRAINING_DATA_PATH,
            mode='a',
            header=False,
            index=False
        )

        recent_transactions.clear()

        print("Retraining model...")

        subprocess.run(["python", "-m", "scripts.model_training"])

        print("✅ Model retrained successfully")

    except Exception as e:

        print("❌ Retraining failed:", e)


def get_risk_level(prob):

    if prob < 0.30:
        return "LOW 🟢"

    elif prob < 0.70:
        return "MEDIUM 🟡"

    else:
        return "HIGH 🔴"


def generate_human_explanation(tx, prob):

    reasons = []

    if tx["amount"] > 10000:
        reasons.append("Large transaction amount")

    if tx["oldbalanceOrg"] > 0:
        if (tx["oldbalanceOrg"] - tx["newbalanceOrig"]) > 0.9 * tx["oldbalanceOrg"]:
            reasons.append("Sender account nearly emptied")

    if tx["type"] in ["CASH_OUT", "TRANSFER"]:
        reasons.append("High-risk transaction type")

    if prob > 0.7:
        reasons.append("Model detected high fraud probability")

    if prob < 0.3:
        return ["Transaction behavior appears normal"]

    if not reasons:
        reasons.append("No strong fraud indicators detected")

    return reasons


def main():

    global tx_counter

    model, preprocessor, drift_detector = load_artifacts()

    if model is None:
        return

    explainer = RealTimeExplainer(
        model,
        preprocessor,
        []
    )

    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT)

    # ✅ DEFAULT STATUS
    r.set("latest_drift_status", json.dumps({"status": "No Drift"}))

    p = r.pubsub()
    p.subscribe(REDIS_CHANNEL)

    print("📡 Listening for real-time transactions...")

    for message in p.listen():

        if message['type'] != 'message':
            continue

        try:

            tx_data = json.loads(message['data'])

            

            tx_df = pd.DataFrame([tx_data])

            tx_df = create_real_time_features(tx_df.iloc[0])
            tx_df = pd.DataFrame([tx_df])

            processed = preprocessor.transform(tx_df)

            fraud_proba = model.predict_proba(processed)[0][1]

            risk_level = get_risk_level(fraud_proba)

            explanation = generate_human_explanation(tx_data, fraud_proba)

            print("\n-----------------------------------")
            print(f"Transaction ID: {tx_data['tx_id']}")
            print(f"Sender: {tx_data['nameOrig']}")
            print(f"Amount: {tx_data['amount']}")
            print(f"Fraud Probability: {fraud_proba:.4f}")
            print(f"Risk Level: {risk_level}")

            if fraud_proba >= PREDICTION_THRESHOLD:
                prediction = "FRAUD 🚨"
                print("🚨 FRAUD")
            else:
                prediction = "NOT FRAUD ✅"
                print("✅ NOT FRAUD")

            print("\n🔎 Explanation:")
            for reason in explanation:
                print(f"• {reason}")

            # ---------------------------
            # SEND TO DASHBOARD
            # ---------------------------
            dashboard_data = {
                "tx_id": tx_data["tx_id"],
                "type": tx_data["type"],
                "amount": tx_data["amount"],
                "fraud_probability": round(float(fraud_proba), 4),
                "risk_level": risk_level,
                "prediction": prediction,
                "explanation": explanation
            }

            r.publish("fraud_results", json.dumps(dashboard_data))
            r.lpush("fraud_results_list", json.dumps(dashboard_data))
            r.ltrim("fraud_results_list", 0, 49)

            feature_window.append({
                "amount": tx_data["amount"],
                "oldbalanceOrg": tx_data["oldbalanceOrg"],
                "newbalanceOrig": tx_data["newbalanceOrig"],
                "oldbalanceDest": tx_data["oldbalanceDest"],
                "newbalanceDest": tx_data["newbalanceDest"]
            })

            recent_transactions.append(tx_data)

            tx_counter += 1

            # ---------------------------
            # DRIFT CHECK
            # ---------------------------
            if tx_counter % WINDOW_SIZE == 0:

                window_df = pd.DataFrame(list(feature_window))

                drift_detected, results = drift_detector.check_drift(window_df)

                print("\n📊 Feature Drift Report")

                for feature, stats in results.items():
                    print(
                        f"{feature} | KS={stats['ks_stat']:.4f} "
                        f"P={stats['p_value']:.6f} "
                        f"Drift={stats['drift']}"
                    )

                if drift_detected:

                    # ⚠ SHOW DRIFT FIRST
                    r.set("latest_drift_status", json.dumps({
                        "status": "DRIFT DETECTED ⚠"
                    }))

                    time.sleep(2)  # allow dashboard to display drift

                    retrain_model(r)

                    model.load_model(MODEL_PATH)

                    # ✅ BACK TO NORMAL
                    r.set("latest_drift_status", json.dumps({
                        "status": "No Drift"
                    }))

                    print("✅ Updated model loaded")

                else:

                    r.set("latest_drift_status", json.dumps({
                        "status": "No Drift"
                    }))

                    print("✅ No significant drift detected")

        except Exception as e:
            print("❌ Processing error:", e)


if __name__ == "__main__":
    main()