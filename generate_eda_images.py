import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import LabelEncoder

# Config
DATA_FILE = r'c:\Users\mdume\Downloads\credit_card_fraud_dataset.csv'
OUTPUT_DIR = 'eda_outputs'

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print("Loading dataset...")
if os.path.exists(DATA_FILE):
    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()
    
    # Drop duplicates
    initial_len = len(df)
    df.drop_duplicates(inplace=True)
    print(f"Removed {initial_len - len(df)} duplicate rows.")
    
    # 1. Class Distribution
    if 'IsFraud' in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(x='IsFraud', data=df)
        plt.title('Fraud Class Distribution')
        plt.savefig(os.path.join(OUTPUT_DIR, 'class_distribution.png'))
        plt.close()
        print("Variables saved: class_distribution.png")
    
    # 2. Transaction Type Distribution
    if 'TransactionType' in df.columns:
        plt.figure(figsize=(10, 6))
        order = df['TransactionType'].value_counts().index
        sns.countplot(y='TransactionType', data=df, order=order)
        plt.title('Transaction Type Distribution')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'transaction_type_distribution.png'))
        plt.close()
        print("Variables saved: transaction_type_distribution.png")
        
    # 3. Correlation Heatmap (requires encoding)
    print("Generating correlation heatmap...")
    df_encoded = df.copy()
    # Drop IDs/Time for correlation
    drop_cols = ['TransactionID', 'Transaction time']
    df_encoded.drop(columns=[c for c in drop_cols if c in df_encoded.columns], inplace=True)
    
    # Encode categorical
    le = LabelEncoder()
    cat_cols = ['MerchantID', 'TransactionType', 'Location']
    for col in cat_cols:
        if col in df_encoded.columns:
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            
    plt.figure(figsize=(12, 10))
    sns.heatmap(df_encoded.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_heatmap.png'))
    plt.close()
    print("Variables saved: correlation_heatmap.png")
    
else:
    print(f"Error: {DATA_FILE} not found.")
