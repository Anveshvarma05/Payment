import redis
import pandas as pd
import time
import json
import os

print("Starting stream_producer.py ...")

REDIS_HOST = 'localhost'
REDIS_PORT = 6379
REDIS_CHANNEL = 'transactions'
DATA_FILE_PATH = os.path.join(os.path.dirname(__file__), 'data', 'training_dataset.csv')
STREAM_DELAY_SECONDS = 1


def main():

    try:
        r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
        r.ping()
        print(f"Connected to Redis at {REDIS_HOST}:{REDIS_PORT}")
    except redis.exceptions.ConnectionError as e:
        print(f"Redis connection error: {e}")
        return

    if not os.path.exists(DATA_FILE_PATH):
        print("Dataset not found.")
        return

    df = pd.read_csv(DATA_FILE_PATH)

    print(f"Streaming {len(df)} transactions...")

    try:
        for index, row in df.iterrows():

            # ---------------------------
            # 🔥 NEW FIX: PAUSE DURING RETRAINING
            # ---------------------------
            status_data = r.get("latest_drift_status")

            if status_data:
                status = json.loads(status_data)["status"]

                if status == "RETRAINING MODEL 🔄":
                    print("⏸ Paused streaming (Model Retraining...)")
                    time.sleep(2)
                    continue
            # ---------------------------

            transaction_data = {
                "tx_id": index + 1,
                "step": int(row["step"]),
                "type": row["type"],
                "amount": float(row["amount"]),
                "nameOrig": row["nameOrig"],
                "oldbalanceOrg": float(row["oldbalanceOrg"]),
                "newbalanceOrig": float(row["newbalanceOrig"]),
                "nameDest": row["nameDest"],
                "oldbalanceDest": float(row["oldbalanceDest"]),
                "newbalanceDest": float(row["newbalanceDest"])
            }

            # 🔥 ADD THIS (DRIFT SIMULATION)
            if index > 50:
                transaction_data["amount"] = float(row["amount"]) * 20




            r.publish(REDIS_CHANNEL, json.dumps(transaction_data))

            print(f"Published TX {transaction_data['tx_id']} | {transaction_data['nameOrig']} | {transaction_data['amount']}")

            time.sleep(STREAM_DELAY_SECONDS)

    except KeyboardInterrupt:
        print("Stopped by user.")


if __name__ == "__main__":
    main()