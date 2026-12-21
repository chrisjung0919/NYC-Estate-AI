
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
from pathlib import Path

# Load cleaned data
df = pd.read_csv("data/processed/nyc_sales_cleaned.csv")

# Create output folder
Path("outputs").mkdir(exist_ok=True)

# Convert borough numbers to names
boroughs = {
    1: "Manhattan",
    2: "Bronx",
    3: "Brooklyn",
    4: "Queens",
    5: "Staten Island"
}

df["BOROUGH NAME"] = df["BOROUGH"].map(boroughs)

# 1. Sale price distribution
plt.figure(figsize=(10, 6))
plt.hist(np.log10(df["SALE PRICE"]), bins=50, edgecolor="black")
plt.title("NYC Property Sale Price Distribution")
plt.xlabel("Log10 Sale Price")
plt.ylabel("Number of Properties")
plt.tight_layout()
plt.savefig("outputs/price_distribution.png")
plt.close()

# 2. Median price by borough
borough_prices = df.groupby("BOROUGH NAME")["SALE PRICE"].median()

fig = px.bar(
    borough_prices.reset_index(),
    x="BOROUGH NAME",
    y="SALE PRICE",
    color="BOROUGH NAME",
    title="Median Property Price by Borough"
)

fig.write_html("outputs/borough_prices.html")

# 3. Historical price trends
yearly_prices = df.groupby("SALE YEAR")["SALE PRICE"].median()

fig = px.line(
    yearly_prices.reset_index(),
    x="SALE YEAR",
    y="SALE PRICE",
    markers=True,
    title="NYC Property Price Trends (2021-2025)"
)

fig.write_html("outputs/price_trends.html")

# 4. Correlation analysis
numeric = df.select_dtypes(include="number")
correlation = numeric.corr()

fig = px.imshow(
    correlation,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    title="Feature Correlation Matrix"
)

fig.write_html("outputs/correlation.html")

# 5. Missing value analysis
print("\nMissing Values (%):")
print((df.isnull().mean() * 100).round(2))

# 6. Property category analysis
print("\nProperty Categories:")
print(df["BUILDING CLASS CATEGORY"].value_counts())

print("\nMedian Price by Borough:")
print(borough_prices)

print("\nTransactions by Year:")
print(df["SALE YEAR"].value_counts().sort_index())

print("\nSale Price Quantiles:")
print(df["SALE PRICE"].quantile([0.50, 0.90, 0.95, 0.99, 1.00]))

print("\nEDA completed successfully!")
