
import pandas as pd
import numpy as np
import joblib
import time

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)
from xgboost import XGBRegressor

# Load cleaned dataset
df = pd.read_csv("data/processed/nyc_sales_cleaned.csv")

# Focus on one-, two-, and three-family homes
df = df[
    df["BUILDING CLASS CATEGORY"].str.startswith(
        ("01 ", "02 ", "03 ")
    )
].copy()

# Select features
categorical_features = [
    "BOROUGH",
    "NEIGHBORHOOD",
    "BUILDING CLASS CATEGORY",
    "ZIP CODE"
]

numerical_features = [
    "RESIDENTIAL UNITS",
    "LAND SQUARE FEET",
    "GROSS SQUARE FEET",
    "BUILDING AGE",
    "SALE YEAR",
    "SALE MONTH"
]

features = categorical_features + numerical_features
target = "SALE PRICE"

# Chronological data split
train = df[df["SALE YEAR"] <= 2023]
validation = df[df["SALE YEAR"] == 2024]
test = df[df["SALE YEAR"] == 2025]

X_train = train[features]
y_train = train[target]

X_val = validation[features]
y_val = validation[target]

X_test = test[features]
y_test = test[target]

print("Training records:", len(train))
print("Validation records:", len(validation))
print("Testing records:", len(test))

# Preprocess numerical features
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Preprocess categorical features
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing pipelines
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Define machine learning models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=4
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        n_jobs=4,
        objective="reg:squarederror"
    )
}

Path("models").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

results = []
best_mae = float("inf")
best_model = None
best_name = None

# Train and compare models
for name, model in models.items():

    print(f"\nTraining {name}...")
    start = time.time()

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_val, predictions)
    rmse = root_mean_squared_error(y_val, predictions)
    r2 = r2_score(y_val, predictions)

    elapsed = time.time() - start

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Training Time": elapsed
    })

    print(f"MAE: ${mae:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R2: {r2:.4f}")
    print(f"Time: {elapsed:.2f} seconds")

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        f"models/{filename}.joblib"
    )

    if mae < best_mae:
        best_mae = mae
        best_name = name
        best_model = pipeline

# Save validation results
results_df = pd.DataFrame(results)
results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nModel Comparison:")
print(results_df.to_string(index=False))

print("\nBest Model:", best_name)

# Save best model
joblib.dump(best_model, "models/best_model.joblib")

print("\nModel training completed!")
