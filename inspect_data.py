import pandas as pd

try:
    df = pd.read_csv(r'c:\Users\mdume\Downloads\credit_card_fraud_dataset.csv')
    print("Columns:")
    for col in df.columns:
        print(f"- {col}")
    print("\nData Types:")
    print(df.dtypes)
    print("\nShape:", df.shape)
    print("\nHead:")
    print(df.head())
    print("\nClass Distribution (if 'Class' or 'Fraud' column exists):")
    possible_target_cols = ['Class', 'Fraud', 'IsFraud', 'class', 'fraud', 'isFraud', 'is_fraud']
    for col in possible_target_cols:
        if col in df.columns:
            print(f"Target column found: {col}")
            print(df[col].value_counts())
            break
except Exception as e:
    print(f"Error: {e}")
