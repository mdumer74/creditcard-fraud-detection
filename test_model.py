import joblib
import os
import numpy as np

MODEL_PATH = 'models/fraud_model.pkl'
SCALER_PATH = 'models/scaler.pkl'

if not os.path.exists(MODEL_PATH):
    print("Model not found!")
    exit(1)

print("Loading model...")
model = joblib.load(MODEL_PATH)
scalers = joblib.load(SCALER_PATH)
print("Model loaded.")

# Construct a test input
# 28 features + amount + (maybe time)
scaler_amt = scalers['amount']
scaled_amt = scaler_amt.transform([[100.0]])[0][0]

features = np.zeros(28)
feature_list = [features, [scaled_amt]]

if 'time' in scalers:
    print("Time scaler found.")
    scaler_time = scalers['time']
    scaled_time = scaler_time.transform([[3600]])[0][0]
    feature_list.append([scaled_time])
else:
    print("No time scaler found.")

final_input = np.concatenate(feature_list).reshape(1, -1)
print(f"Input shape: {final_input.shape}")

prob = model.predict_proba(final_input)[0][1]
print(f"Prediction probability: {prob}")
print("Verification Successful.")
