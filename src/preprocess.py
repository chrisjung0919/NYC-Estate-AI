import pandas as pd
from pathlib import Path

# Find all Excel files
files = sorted(Path("data/raw").glob("*.xlsx"))

datasets = []

# Read each Excel file
for file in files:
    print(f"Loading: {file.name}")

    raw = pd.read_excel(file, header=None)

    # Find the row containing the column headers
    header_row = next(
        i for i, row in raw.iterrows()
        if "SALE PRICE" in row.astype(str).str.strip().str.upper().values
    )

    df = pd.read_excel(file, header=header_row)

    # Standardize column names
    df.columns = df.columns.str.strip().str.upper()

    datasets.append(df)

# Combine all datasets
combined = pd.concat(datasets, ignore_index=True)

# Save combined dataset
combined.to_csv("data/raw/nyc_sales.csv", index=False)

print("\nDataset combined successfully!")
print("Files loaded:", len(files))
print("Dataset shape:", combined.shape)

print("\nColumn names:")
print(combined.columns.tolist())

print("\nFirst 5 rows:")
print(combined.head())

print("\nMissing values:")
print(combined.isnull().sum())