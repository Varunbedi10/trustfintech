import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

# 🔹 Load model + columns
model = joblib.load("fraud_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# 🔹 Load test data
test_trans = pd.read_csv("test_transaction.csv")
test_identity = pd.read_csv("test_identity.csv")

# Keep original data for output
original_data = test_trans.copy()

# Merge with identity
df = test_trans.merge(test_identity, on="TransactionID", how="left")

print(f"Test data shape: {df.shape}")

# 🔹 Preprocessing (MUST match training)
def preprocess(df):
    # Drop IDs and raw time
    df_processed = df.drop(columns=['TransactionID', 'TransactionDT'], errors='ignore')
    
    # Create time features from TransactionDT
    df_processed['hour'] = (df['TransactionDT'] // 3600) % 24
    df_processed['day'] = (df['TransactionDT'] // (3600 * 24)) % 7
    
    # Amount-based features
    df_processed['amt_to_mean_card1'] = df_processed['TransactionAmt'] / df_processed.groupby('card1')['TransactionAmt'].transform('mean')
    df_processed['amt_std_card1'] = df_processed.groupby('card1')['TransactionAmt'].transform('std')
    df_processed['amt_zscore_card1'] = (
        (df_processed['TransactionAmt'] - df_processed.groupby('card1')['TransactionAmt'].transform('mean')) /
        (df_processed['amt_std_card1'] + 1)
    )
    df_processed['tx_count_card1'] = df_processed.groupby('card1')['TransactionAmt'].transform('count')
    
    # Frequency features
    df_processed['card1_freq'] = df_processed['card1'].map(df_processed['card1'].value_counts())
    df_processed['email_freq'] = df_processed['P_emaildomain'].map(df_processed['P_emaildomain'].value_counts())
    
    # Amount anomaly flag
    df_processed['is_high_amt'] = (df_processed['TransactionAmt'] > df_processed['TransactionAmt'].quantile(0.95)).astype(int)
    
    # Fill missing values
    for col in df_processed.columns:
        if df_processed[col].dtype == 'object':
            df_processed[col] = df_processed[col].fillna('missing')
        else:
            df_processed[col] = df_processed[col].fillna(-999)
    
    # Encode categorical features
    for col in df_processed.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
    
    # Fill missing columns
    for col in model_columns:
        if col not in df_processed.columns:
            df_processed[col] = 0
    
    # Select only model columns and reorder
    df_processed = df_processed[model_columns]
    
    return df_processed


# 🔹 Apply preprocessing
X = preprocess(df)

# 🔹 Predict
probs = model.predict_proba(X)[:, 1]
preds = (probs > 0.5).astype(int)

# 🔹 Add results to original data
original_data['fraud_probability'] = probs
original_data['is_fraud'] = preds

# 🔹 Filter only fraud transactions
fraud_transactions = original_data[original_data['is_fraud'] == 1].copy()

# 🔹 Save output (fraud transactions only)
fraud_transactions.to_csv("fraud_transactions.csv", index=False)

print(f"✅ Found {len(fraud_transactions)} fraud transactions")
print(f"✅ Results saved to fraud_transactions.csv")