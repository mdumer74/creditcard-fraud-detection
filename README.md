# Fraud Transaction Classification with EDA, ML Modeling & Gradio Alert Interface

This project implements a complete Machine Learning pipeline to detect fraudulent credit card transactions. It focuses on handling highly imbalanced data and prioritizing Recall to catch as many fraudulent cases as possible.

## Project Structure
- `train_model.py`: Main script for data loading, EDA, preprocessing, model training, and evaluation.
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
   - The code looks for `creditcard.csv` in this directory.
   - **Note**: If `creditcard.csv` is not found, the system automatically generates a **synthetic dataset** so you can run the pipeline immediately for demonstration purposes.

3. **Train the Model**:
   ```bash
   python train_model.py
   ```
   This will:
   - Perform EDA and save plots to `eda_outputs/`.
   - Train Logistic Regression, Random Forest, and XGBoost models.
   - Handle class imbalance using SMOTE.
   - Save the best model (based on Recall) to `models/fraud_model.pkl`.

4. **Run the Interface**:
   ```bash
   python app.py
   ```
   This will launch a local web app where you can test transaction parameters.

## Methodology
- **Preprocessing**: RobustScaler is used for 'Amount' and 'Time' to handle outliers.
- **Imbalance Handling**: SMOTE (Synthetic Minority Over-sampling Technique) is applied to the training data.
- **Models**:
  - Logistic Regression (Baseline)
  - Random Forest (Ensemble)
  - XGBoost (Gradient Boosting)
- **Evaluation**: The primary metric is **Recall** (Sensitivity) to minimize false negatives (missed fraud).

## Author
Implementation of a robust Fraud Detection System.
