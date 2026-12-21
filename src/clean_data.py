
import pandas as pd
import numpy as np

# Load combined dataset
df = pd.read_csv("data/raw/nyc_sales.csv", low_memory=False)

print("Original shape:", df.shape)

df.columns = (
    df.columns
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
    .str.upper()
)

# Select useful columns
columns = [
    "BOROUGH",
    "NEIGHBORHOOD",
    "BUILDING CLASS CATEGORY",
    "ZIP CODE",
    "RESIDENTIAL UNITS",
    "LAND SQUARE FEET",
    "GROSS SQUARE FEET",
    "YEAR BUILT",
    "SALE DATE",
    "SALE PRICE"
]

df = df[columns].copy()

# Convert numerical columns
numeric_columns = [
    "BOROUGH",
    "ZIP CODE",
    "RESIDENTIAL UNITS",
    "LAND SQUARE FEET",
    "GROSS SQUARE FEET",
    "YEAR BUILT",
    "SALE PRICE"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(",", "").str.replace("$", "", regex=False),
        errors="coerce"
    )

# Convert sale date
df["SALE DATE"] = pd.to_datetime(
    df["SALE DATE"], errors="coerce", format="mixed"
)

# Keep residential properties
df = df[df["RESIDENTIAL UNITS"] > 0]

# Remove invalid or nominal sale prices
df = df[df["SALE PRICE"] >= 10000]

# Remove missing essential values
df = df.dropna(subset=[
    "BOROUGH", "NEIGHBORHOOD",
    "BUILDING CLASS CATEGORY",
    "SALE PRICE", "SALE DATE"
])

# Keep transactions from 2021 to 2025
df = df[df["SALE DATE"].dt.year.between(2021, 2025)]

# Feature engineering
df["SALE YEAR"] = df["SALE DATE"].dt.year
df["SALE MONTH"] = df["SALE DATE"].dt.month

df["BUILDING AGE"] = df["SALE YEAR"] - df["YEAR BUILT"]

# Mark invalid building information as missing
df.loc[
    (df["YEAR BUILT"] <= 0) | (df["BUILDING AGE"] < 0),
    "BUILDING AGE"
] = np.nan

for col in ["LAND SQUARE FEET", "GROSS SQUARE FEET", "ZIP CODE"]:
    df.loc[df[col] <= 0, col] = np.nan

# Save cleaned dataset
df.to_csv("data/processed/nyc_sales_cleaned.csv", index=False)

print("Cleaned shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nPrice statistics:")
print(df["SALE PRICE"].describe())

print("\nFirst 5 rows:")
print(df.head())

print("\nData cleaning completed!")
