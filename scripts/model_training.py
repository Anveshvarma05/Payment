import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from scripts.data_generator import generate_synthetic_data
from scripts.feature_engineering import create_batch_features, get_preprocessor
from scripts.evaluation import print_classification_report
from scripts.visualization import (
    plot_confusion_matrix, 
    plot_roc_curve, 
    plot_feature_importance,
    plot_amount_distribution
)

# -----------------------------
# Define paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'training_dataset.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'fraud_detection_model.json')  # changed to .json for save_model()
PREPROCESSOR_PATH = os.path.join(BASE_DIR, 'models', 'preprocessor.joblib')
REPORTS_PATH = os.path.join(BASE_DIR, 'reports')

# Create directories if they don't exist
for path in [os.path.dirname(DATA_PATH), os.path.dirname(MODEL_PATH), REPORTS_PATH]:
    os.makedirs(path, exist_ok=True)

# -----------------------------
# Main training pipeline
# -----------------------------
def main():
    """Main function to train and evaluate the XGBoost fraud detection model."""
    
    # 1. Load or generate data
    # if not os.path.exists(DATA_PATH):
    #     print(f"Dataset not found at {DATA_PATH}. Generating new data...")
    #     df = generate_synthetic_data(num_records=50000)
    #     df.to_csv(DATA_PATH, index=False)
    # else:
    #     print(f"Loading dataset from {DATA_PATH}...")
    #     df = pd.read_csv(DATA_PATH)

    if not os.path.exists(DATA_PATH):
      print(f"Dataset not found at {DATA_PATH}. Generating new data...")
      df = generate_synthetic_data(num_records=50000)
      df.to_csv(DATA_PATH, index=False)
    else:
      print(f"Loading dataset from {DATA_PATH}...")
      df = pd.read_csv(DATA_PATH, low_memory=False)

    # Ensure numeric columns are numeric
    numeric_cols = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # remove rows that became NaN after conversion
    df = df.dropna(subset=numeric_cols)

    # 🔥 ADD THESE LINES (FAST TRAINING)
    df = df.sample(n=min(len(df), 600000), random_state=42)
    df = df.reset_index(drop=True)


    # 2. Feature Engineering
    print("Performing feature engineering...")
    df = create_batch_features(df)
    
    # 3. Define features and target
    X = df.drop('isFraud', axis=1)
    y = df['isFraud']

    # 4. Split data
    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 5. Preprocessing
    print("Fitting data preprocessor...")
    preprocessor = get_preprocessor(X_train)
    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Save the preprocessor
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"✅ Preprocessor saved to {PREPROCESSOR_PATH}")

    # 6. Model Training
    # print("Training XGBoost model...")
    # scale_pos_weight = y_train.value_counts()[0] / y_train.value_counts()[1]

    # model = XGBClassifier(
    #     objective='binary:logistic',
    #     eval_metric='logloss',  # ✅ replaces deprecated label encoder
    #     use_label_encoder=False,  # ✅ ensures no 'use_label_encoder' issue
    #     scale_pos_weight=scale_pos_weight,
    #     random_state=42,
    #     n_estimators=200,
    #     learning_rate=0.05,
    #     max_depth=6,
    #     subsample=0.8,
    #     colsample_bytree=0.8
    # )




        # 6. Model Training
    print("Training XGBoost model...")
    scale_pos_weight = y_train.value_counts()[0] / y_train.value_counts()[1]

    model = XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        scale_pos_weight=scale_pos_weight,

        # FAST + STABLE SETTINGS
        n_estimators=50,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=1
    )

    model.fit(X_train_processed, y_train)






    # model.fit(X_train_processed, y_train)
    
    # Save the model using XGBoost’s native save_model
    model.save_model(MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")

    # 7. Evaluation
    print("\n--- Model Evaluation ---")
    y_pred = model.predict(X_test_processed)
    print_classification_report(y_test, y_pred)

    # 8. Visualization
    print("\nGenerating and saving performance plots...")
    plot_confusion_matrix(y_test, y_pred, path=os.path.join(REPORTS_PATH, 'confusion_matrix.png'))
    plot_roc_curve(model, X_test_processed, y_test, path=os.path.join(REPORTS_PATH, 'roc_curve.png'))
    
    # Get feature names for importance plot
    cat_features_out = preprocessor.named_transformers_['cat'].get_feature_names_out()
    feature_names = np.concatenate([
        preprocessor.named_transformers_['num'].feature_names_in_,
        cat_features_out
    ])
    
    plot_feature_importance(model, feature_names, path=os.path.join(REPORTS_PATH, 'feature_importance.png'))
    plot_amount_distribution(df, path=os.path.join(REPORTS_PATH, 'amount_distribution.png'))
    print(f"✅ Plots saved to {REPORTS_PATH}")

    print("\n🎯 Training complete! Your model is ready for real-time fraud detection.")

# -----------------------------
# Entry Point
# -----------------------------
if __name__ == '__main__':
    main()
