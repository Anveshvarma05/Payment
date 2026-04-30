import streamlit as st
import redis
import json
import pandas as pd
from streamlit_autorefresh import st_autorefresh

# ---------------------------
# CONFIG
# ---------------------------
REDIS_HOST = 'localhost'
REDIS_PORT = 6379

st.set_page_config(page_title="Fraud Dashboard", layout="wide")

# ---------------------------
# AUTO REFRESH
# ---------------------------
st_autorefresh(interval=1000, key="refresh")

# ---------------------------
# REDIS
# ---------------------------
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)

# ---------------------------
# SESSION STATE
# ---------------------------
if "transactions" not in st.session_state:
    st.session_state.transactions = []

if "last_seen_tx" not in st.session_state:
    st.session_state.last_seen_tx = 0

if "selected_tx" not in st.session_state:
    st.session_state.selected_tx = None

# ---------------------------
# HEADER
# ---------------------------
st.title("🚨 Real-Time Fraud Monitoring Dashboard")

# ---------------------------
# FETCH NEW TX
# ---------------------------
def fetch_latest():
    data = r.lrange("fraud_results_list", 0, 0)
    if data:
        return json.loads(data[0])
    return None

# ---------------------------
# FETCH DRIFT
# ---------------------------
def fetch_drift():
    data = r.get("latest_drift_status")
    if data:
        return json.loads(data)["status"]
    return "No Drift"

# ---------------------------
# STREAM ONE BY ONE
# ---------------------------
latest = fetch_latest()

if latest:
    if latest["tx_id"] != st.session_state.last_seen_tx:
        st.session_state.transactions.append(latest)
        st.session_state.last_seen_tx = latest["tx_id"]

# ---------------------------
# DATAFRAME
# ---------------------------
df = pd.DataFrame(st.session_state.transactions)

# ---------------------------
# METRICS
# ---------------------------
col1, col2, col3 = st.columns(3)

total_tx = len(st.session_state.transactions)
fraud_tx = len([t for t in st.session_state.transactions if t["prediction"] == "FRAUD 🚨"])
drift_status = fetch_drift()

col1.metric("Total Transactions", total_tx)
col2.metric("Fraud Detected", fraud_tx)
col3.metric("Drift Status", drift_status)

# ---------------------------
# 🔥 IMPROVED DRIFT DISPLAY (ONLY CHANGE)
# ---------------------------
if drift_status == "DRIFT DETECTED ⚠":
    st.warning("⚠ Drift Detected in incoming transactions")

elif drift_status == "RETRAINING MODEL 🔄":
    st.info("🔄 Model is Retraining... please wait")

elif drift_status == "No Drift":
    st.success("✅ System Stable - No Drift")

# ---------------------------
# ANALYTICS
# ---------------------------
st.subheader("📊 Fraud Analytics")

if not df.empty:
    col1, col2 = st.columns(2)

    fraud_counts = df["prediction"].value_counts()
    col1.bar_chart(fraud_counts)

    col2.line_chart(df["fraud_probability"].tail(50))

# ---------------------------
# TABLE (ALL TRANSACTIONS)
# ---------------------------
st.subheader("📡 Live Transactions")

if not df.empty:
    st.dataframe(df, use_container_width=True)

# ---------------------------
# FRAUD ALERT
# ---------------------------
if not df.empty:
    latest_row = df.iloc[-1]

    if latest_row["prediction"] == "FRAUD 🚨":
        st.error(f"🚨 FRAUD ALERT! TX {latest_row['tx_id']} | ₹{latest_row['amount']}")

# ---------------------------
# TRANSACTION INSPECTION
# ---------------------------
st.subheader("🔍 Transaction Inspection")

if not df.empty:
    tx_ids = df["tx_id"].tolist()

    if st.session_state.selected_tx is None:
        st.session_state.selected_tx = tx_ids[-1]

    selected = st.selectbox(
        "Select Transaction ID",
        tx_ids,
        index=tx_ids.index(st.session_state.selected_tx),
        key="tx_selector"
    )

    if selected != st.session_state.selected_tx:
        st.session_state.selected_tx = selected

    selected_data = df[df["tx_id"] == st.session_state.selected_tx].iloc[0]

    st.write("### Details")
    st.write(f"Transaction ID: {selected_data['tx_id']}")
    st.write(f"Type: {selected_data['type']}")
    st.write(f"Amount: ₹{selected_data['amount']}")
    st.write(f"Fraud Probability: {selected_data['fraud_probability']}")
    st.write(f"Risk Level: {selected_data['risk_level']}")
    st.write(f"Prediction: {selected_data['prediction']}")

    # ---------------------------
    # EXPLANATION
    # ---------------------------
    st.subheader("🧠 Top Fraud Factors")

    explanation = selected_data.get("explanation", None)

    if isinstance(explanation, dict):
        for key, val in explanation.items():
            st.write(f"• {key} → {val}")

    elif isinstance(explanation, list):
        for item in explanation:
            st.write(f"• {item}")

    else:
        st.write("No explanation available")