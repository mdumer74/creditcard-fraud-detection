import gradio as gr
import joblib
import pandas as pd
import numpy as np
import os

# Define paths
MODEL_PATH = os.path.join('models', 'model.pkl')
ENCODER_PATH = os.path.join('models', 'encoders.pkl')

# Load artifacts
print("Loading model and encoders...")
model = joblib.load(MODEL_PATH)
encoders = joblib.load(ENCODER_PATH)

def safe_transform(encoder, value):
    try:
        return encoder.transform([str(value)])[0]
    except ValueError:
        # Handle unseen labels: map to the first class (index 0) or a specific "unknown" behavior
        # For this demo, we'll strip whitespace and try again, or default to 0
        try:
            return encoder.transform([str(value).strip()])[0]
        except ValueError:
            print(f"Warning: Unseen label '{value}' for encoder. Defaulting to 0.")
            return 0

def predict_fraud(amount, merchant_id, transaction_type, location):
    # Prepare input dataframe matching the training columns
    # Columns expected: 'Amount', 'MerchantID', 'TransactionType', 'Location'
    # Wait, the training script cleaned columns. 
    # Let's ensure the order matches X columns from training.
    # The encoders dict keys are: 'MerchantID', 'TransactionType', 'Location'
    
    # Encode inputs
    enc_merchant = safe_transform(encoders['MerchantID'], merchant_id)
    enc_type = safe_transform(encoders['TransactionType'], transaction_type)
    enc_location = safe_transform(encoders['Location'], location)
    
    # Create DataFrame (single row)
    # Note: Column names must match what was used in training (minus stripped whitespace)
    input_data = pd.DataFrame({
        'Amount': [amount],
        'MerchantID': [enc_merchant],
        'TransactionType': [enc_type],
        'Location': [enc_location]
    })
    
    # Ensure correct column order (Amount, MerchantID, TransactionType, Location)
    # The dictionary order is preserved in recent Python, but let's be safe if we knew the training order.
    # Since we dropped TransactionID and Time, the order is likely: Amount, MerchantID, TransactionType, Location (based on df.drop logic)
    # Actually, pandas columns are in order of original csv minus dropped. 
    # Original: TransactionID, Transaction time, Amount, MerchantID, TransactionType, Location, IsFraud
    # Dropped: TransactionID, Transaction time
    # Remaining features: Amount, MerchantID, TransactionType, Location
    input_data = input_data[['Amount', 'MerchantID', 'TransactionType', 'Location']]

    # Predict
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] # Probability of class 1 (Fraud)

    result = "Fraud" if prediction == 1 else "Legitimate"
    return result, f"{probability:.2%}"

# Get options for dropdowns
type_options = list(encoders['TransactionType'].classes_)
location_options = list(encoders['Location'].classes_)

# Create Interface
iface = gr.Interface(
    fn=predict_fraud,
    inputs=[
        gr.Number(label="Amount"),
        gr.Textbox(label="Merchant ID (e.g., M12345)"),
        gr.Dropdown(choices=type_options, label="Transaction Type"),
        gr.Dropdown(choices=location_options, label="Location")
    ],
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Textbox(label="Fraud Probability")
    ],
    title="Credit Card Fraud Detection System",
    description="Enter transaction details to check for potential fraud."
)

if __name__ == "__main__":
    iface.launch(server_name="127.0.0.1", server_port=7860, share=True)
