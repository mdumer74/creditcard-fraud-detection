# Fraud Transaction Classification with EDA, ML Modeling & Gradio Alert Interface

This project implements a complete Machine Learning pipeline to detect fraudulent credit card transactions. It focuses on handling highly imbalanced data and prioritizing Recall to catch as many fraudulent cases as possible.

## Project Structure
- `train_model.py`: Main script for data loading, preprocessing, model training, and evaluation.
- `app.py`: Gradio web interface for real-time fraud detection alerts.
- `project_notebook.ipynb`: Jupyter Notebook version for educational purposes.
- `models/`: Directory where trained models and scalers are saved.
- `eda_outputs/`: Directory for generated EDA plots.

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Availability**:
   - The code looks for `credit_card_fraud_dataset.csv` (or configured path).
   - Ensure the dataset is downloaded and placed in the project directory or accessible path.

3. **Train the Model**:
   ```bash
   python train_model.py
   ```
   This will:
   - Perform preprocessing and handle class imbalance.
   - Train a Random Forest model.
   - Save the trained model and encoders to the `models/` directory.

4. **Run the Interface**:
   ```bash
   python app.py
   ```
   This will launch a local web app (usually at `http://127.0.0.1:7860`) where you can enter transaction details and get fraud predictions.

## Methodology
- **Preprocessing**: 
    - Duplicate removal.
    - `LabelEncoder` for categorical variables (`MerchantID`, `TransactionType`, `Location`).
    - `RobustScaler` for numerical features (`Amount`).
- **Imbalance Handling**: Class weights or SMOTE (depending on the script version used) are applied to handle the skew in fraud data.
- **Models**:
  - Random Forest Classifier (Primary Model)
- **Evaluation**: The primary metric is **Recall** (Sensitivity) to minimize false negatives (missed fraud), along with F1-Score and Accuracy.

## Author
Implementation of a robust Fraud Detection System.
