import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# ==============================
# Feature configuration (PaySim)
# ==============================

CATEGORICAL_FEATURES = ['type']

NUMERICAL_FEATURES = [
    'step',
    'amount',
    'oldbalanceOrg',
    'newbalanceOrig',
    'oldbalanceDest',
    'newbalanceDest',
    'initiator_balance_change',
    'recipient_balance_change'
]

# ==============================
# Batch feature engineering
# ==============================

def create_batch_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering for PaySim dataset (training phase)
    """

    df['initiator_balance_change'] = df['oldbalanceOrg'] - df['newbalanceOrig']
    df['recipient_balance_change'] = df['newbalanceDest'] - df['oldbalanceDest']

    return df

# ==============================
# Real-time feature engineering
# ==============================

def create_real_time_features(transaction_data: pd.Series, state=None) -> pd.Series:
    """
    Feature engineering for single transaction (real-time)
    """

    transaction_data = transaction_data.copy()

    transaction_data['initiator_balance_change'] = (
        transaction_data['oldbalanceOrg'] - transaction_data['newbalanceOrig']
    )

    transaction_data['recipient_balance_change'] = (
        transaction_data['newbalanceDest'] - transaction_data['oldbalanceDest']
    )

    return transaction_data

# ==============================
# Preprocessing pipeline
# ==============================

def get_preprocessor(df: pd.DataFrame):
    """
    Builds preprocessing pipeline
    """

    for col in NUMERICAL_FEATURES:
        if col not in df.columns:
            df[col] = 0

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERICAL_FEATURES),
            ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )

    preprocessor.fit(df)
    return preprocessor
