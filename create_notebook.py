import json

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Fraud Transaction Classification with EDA, ML Modeling & Gradio Alert Interface\n",
    "\n",
    "## Project Overview\n",
    "This notebook demonstrates a complete ML pipeline to detect credit card fraud using the provided dataset. \n",
    "We handle class imbalance and prioritize Recall to minimize missed fraudulent transactions."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import os\n",
    "import joblib\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import RobustScaler, LabelEncoder\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from sklearn.metrics import classification_report, confusion_matrix, recall_score, f1_score, roc_auc_score\n",
    "from imblearn.over_sampling import SMOTE\n",
    "import xgboost as xgb\n",
    "\n",
    "# Config\n",
    "RANDOM_STATE = 42\n",
    "DATA_FILE = 'credit_card_fraud_dataset.csv'"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Data Loading\n",
    "Loading the dataset and performing initial cleanup."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "if os.path.exists(DATA_FILE):\n",
    "    print(f\"Loading {DATA_FILE}...\")\n",
    "    df = pd.read_csv(DATA_FILE)\n",
    "    # Clean column names\n",
    "    df.columns = df.columns.str.strip()\n",
    "    \n",
    "    # Remove duplicates\n",
    "    print(f\"Original shape: {df.shape}\")\n",
    "    df.drop_duplicates(inplace=True)\n",
    "    print(f\"Shape after dropping duplicates: {df.shape}\")\n",
    "    \n",
    "    print(df.head())\n",
    "else:\n",
    "    print(\"Dataset file not found! Please ensure 'credit_card_fraud_dataset.csv' is in the directory.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. EDA (Exploratory Data Analysis)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "if 'IsFraud' in df.columns:\n",
    "    plt.figure(figsize=(6,4))\n",
    "    sns.countplot(x='IsFraud', data=df)\n",
    "    plt.title('Fraud Class Distribution')\n",
    "    plt.show()\n",
    "else:\n",
    "    print(\"Target column 'IsFraud' not found!\")\n",
    "\n",
    "# Transaction Type Distribution\n",
    "if 'TransactionType' in df.columns:\n",
    "    plt.figure(figsize=(10,5))\n",
    "    sns.countplot(y='TransactionType', data=df, order=df['TransactionType'].value_counts().index)\n",
    "    plt.title('Transaction Type Distribution')\n",
    "    plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Preprocessing"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Drop Identifier and Time (if complex)\n",
    "cols_to_drop = ['TransactionID', 'Transaction time']\n",
    "df_clean = df.drop(columns=[col for col in cols_to_drop if col in df.columns])\n",
    "\n",
    "# Encode Categorical Variables\n",
    "cat_cols = ['MerchantID', 'TransactionType', 'Location']\n",
    "label_encoders = {}\n",
    "\n",
    "for col in cat_cols:\n",
    "    if col in df_clean.columns:\n",
    "        le = LabelEncoder()\n",
    "        df_clean[col] = le.fit_transform(df_clean[col].astype(str))\n",
    "        label_encoders[col] = le\n",
    "\n",
    "# Scale Amount\n",
    "scaler = RobustScaler()\n",
    "df_clean['Amount'] = scaler.fit_transform(df_clean['Amount'].values.reshape(-1, 1))\n",
    "\n",
    "X = df_clean.drop('IsFraud', axis=1)\n",
    "y = df_clean['IsFraud']\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)\n",
    "\n",
    "# SMOTE for balancing\n",
    "print(\"Applying SMOTE...\")\n",
    "smote = SMOTE(random_state=RANDOM_STATE)\n",
    "X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)\n",
    "print(f\"Resampled Train shape: {y_train_sm.value_counts()}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Model Training & Evaluation"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "models = {\n",
    "    'Logistic Regression': LogisticRegression(max_iter=1000),\n",
    "    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),\n",
    "    'XGBoost': xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')\n",
    "}\n",
    "\n",
    "for name, model in models.items():\n",
    "    print(f\"Training {name}...\")\n",
    "    model.fit(X_train_sm, y_train_sm)\n",
    "    y_pred = model.predict(X_test)\n",
    "    \n",
    "    print(f\"--- {name} Results ---\")\n",
    "    print(f\"Recall: {recall_score(y_test, y_pred):.4f}\")\n",
    "    print(f\"F1 Score: {f1_score(y_test, y_pred):.4f}\")\n",
    "    print(classification_report(y_test, y_pred))\n",
    "    print(\"-\"*30)"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open('project_notebook.ipynb', 'w') as f:
    json.dump(notebook_content, f, indent=1)
    
print("Notebook created.")
