import kagglehub
import pandas as pd
import glob
import os

print("Downloading/Loading dataset from Kaggle...")
path = kagglehub.dataset_download("nelgiriyewithana/credit-card-fraud-detection-dataset-2023")
print("Path:", path)

csv_files = glob.glob(os.path.join(path, "*.csv"))
if csv_files:
    data_file = csv_files[0]
    print(f"Reading {data_file}...")
    df = pd.read_csv(data_file, nrows=5)
    print("Columns:", df.columns.tolist())
    print("Head:\n", df.head())
else:
    print("No CSV found.")
