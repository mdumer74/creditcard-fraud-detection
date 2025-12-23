import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import os

# Define paths
DATA_PATH = r'c:\Users\mdume\Downloads\credit_card_fraud_dataset.csv'
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')
ENCODER_PATH = os.path.join(MODEL_DIR, 'encoders.pkl')

def train():
    print("Loading dataset...")
    try:
        df = pd.read_csv(DATA_PATH)
        # Clean column names by stripping whitespace
        df.columns = df.columns.str.strip()
        # Remove duplicate rows
        initial_len = len(df)
        df.drop_duplicates(inplace=True)
        print(f"Removed {initial_len - len(df)} duplicate rows.")
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATA_PATH}")
        return

    # Basic preprocessing
    print("Preprocessing...")
    
    # Drop TransactionID as it's likely just an identifier
    if 'TransactionID' in df.columns:
        df = df.drop(columns=['TransactionID'])
    
    # Handle potentially problematic columns
    # For now, we will treat 'Transaction time' by dropping it for simplicity in this iteration, 
    # or we could parse it? Let's drop it to start simple as valid dates/times might be complex string formats
    # Re-evaluating: 'Transaction time' might be useful if converted to hours, but let's see. 
    # The snippet showed '0s', '50:35.5' etc? It might be relative time. 
    # Let's drop it for the MVP to ensure model trains without date parsing errors.
    if 'Transaction time' in df.columns:
        df = df.drop(columns=['Transaction time'])

    # Encode categorical columns
    categorical_cols = ['MerchantID', 'TransactionType', 'Location']
    encoders = {}
    
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            # Convert to string to ensure consistency
            df[col] = df[col].astype(str)
            df[col] = le.fit_transform(df[col])
            encoders[col] = le
    
    # Target variable
    target_col = 'IsFraud'
    if target_col not in df.columns:
        print(f"Error: Target column '{target_col}' not found.")
        return

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    print("Training Random Forest Classifier...")
    # Using class_weight='balanced' to handle potential class imbalance
    clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    clf.fit(X_train, y_train)

    # Evaluate
    print("Evaluating...")
    y_pred = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # Save artifacts
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(encoders, ENCODER_PATH)
    print(f"Model saved to {MODEL_PATH}")
    print(f"Encoders saved to {ENCODER_PATH}")

if __name__ == "__main__":
    train()
