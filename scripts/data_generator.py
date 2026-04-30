import pandas as pd
import numpy as np
import time
import random
from datetime import datetime, timedelta


def generate_synthetic_data(num_records=10000):
    """Generates a synthetic dataset for fraud detection."""
    print(f"Generating {num_records} synthetic transactions...")
    start_time = datetime(2023, 1, 1)

    data = {
        'step': range(1, num_records + 1),
        'transactionType': [],
        'amount': [],
        'initiator': [],
        'recipient': [],
        'oldBalInitiator': [],
        'newBalInitiator': [],
        'oldBalRecipient': [],
        'newBalRecipient': [],
        'isFraud': [],
        'deviceID': [],
        'location': [],
        'timestamp': []
    }

    initiator_ids = [f'C{random.randint(1000, 9999)}' for _ in range(num_records // 10)]
    recipient_ids = [f'M{random.randint(1000, 9999)}' for _ in range(num_records // 20)]
    device_ids = [f'D{random.randint(100, 999)}' for _ in range(num_records // 50)]
    locations = ['USA', 'CAN', 'MEX', 'GBR', 'DEU', 'FRA', 'NGA', 'IND', 'CHN', 'RUS']

    for i in range(num_records):
        is_fraud = np.random.choice([0, 1], p=[0.98, 0.02]) # 2% fraud rate
        tx_type = random.choice(['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN'])

        if is_fraud:
            amount = np.random.uniform(1000, 50000) # Higher amounts for fraud
            if tx_type in ['CASH_OUT', 'TRANSFER']:
                amount *= 2 # Even higher for cash_out/transfer fraud
        else:
            amount = np.random.uniform(1, 1000)

        initiator = random.choice(initiator_ids)
        recipient = random.choice(recipient_ids)
        old_bal_initiator = amount * np.random.uniform(1, 10)
        new_bal_initiator = old_bal_initiator - amount
        old_bal_recipient = np.random.uniform(0, 100000)
        new_bal_recipient = old_bal_recipient + amount
        
        if new_bal_initiator < 0: # Ensure balance doesn't go negative
            new_bal_initiator = 0
            old_bal_initiator = amount

        if is_fraud and tx_type in ['CASH_OUT', 'TRANSFER']:
             # Common fraud pattern: drain account
            new_bal_initiator = 0
            amount = old_bal_initiator

        data['transactionType'].append(tx_type)
        data['amount'].append(round(amount, 2))
        data['initiator'].append(initiator)
        data['recipient'].append(recipient)
        data['oldBalInitiator'].append(round(old_bal_initiator, 2))
        data['newBalInitiator'].append(round(new_bal_initiator, 2))
        data['oldBalRecipient'].append(round(old_bal_recipient, 2))
        data['newBalRecipient'].append(round(new_bal_recipient, 2))
        data['isFraud'].append(is_fraud)
        data['deviceID'].append(random.choice(device_ids))
        data['location'].append(random.choice(locations))
        data['timestamp'].append((start_time + timedelta(seconds=i*10)).isoformat())
        
    df = pd.DataFrame(data)
    print("Dataset generation complete.")
    return df

if __name__ == '__main__':
    # This part is for standalone execution if needed
    import os
    
    DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data')
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        
    dataset_file = os.path.join(DATA_PATH, 'training_dataset.csv')
    df = generate_synthetic_data(25000)
    df.to_csv(dataset_file, index=False)
    print(f"Data saved to {dataset_file}")
