
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

# Load cleaned dataset
df = pd.read_csv("data/processed/nyc_sales_cleaned.csv")

# Use the same property categories as training
df = df[
    df["BUILDING CLASS CATEGORY"].str.startswith(
        ("01 ", "02 ", "03 ")
    )
].copy()

# Load previously trained models
models = {
    "Linear Regression": joblib.load(
        "models/linear_regression.joblib"
    ),
    "Random Forest": joblib.load(
        "models/random_forest.joblib"
    ),
    "XGBoost": joblib.load(
        "models/xgboost.joblib"
    )
}

features = models["XGBoost"].feature_names_in_.tolist()
target = "SALE PRICE"

# Chronological split
train = df[df["SALE YEAR"] <= 2023]
validation = df[df["SALE YEAR"] == 2024]
test = df[df["SALE YEAR"] == 2025]

X_train = train[features]
y_train = train[target]

X_val = validation[features]
y_val = validation[target]

X_test = test[features]
y_test = test[target]

# Compare original models
results = []
best_mae = float("inf")
best_model = None
best_name = None

for name, model in models.items():

    predictions = np.maximum(model.predict(X_val), 0)
    mae = mean_absolute_error(y_val, predictions)

    results.append({
        "Model": name,
        "Validation MAE": mae
    })

    if mae < best_mae:
        best_mae = mae
        best_model = model
        best_name = name

# XGBoost hyperparameter tuning
parameter_options = [
    {
        "model__max_depth": 4,
        "model__n_estimators": 300,
        "model__learning_rate": 0.05
    },
    {
        "model__max_depth": 6,
        "model__n_estimators": 500,
        "model__learning_rate": 0.03
    },
    {
        "model__max_depth": 8,
        "model__n_estimators": 300,
        "model__learning_rate": 0.05
    }
]

for i, params in enumerate(parameter_options, 1):

    print(f"\nTesting XGBoost configuration {i}...")

    candidate = clone(models["XGBoost"])
    candidate.set_params(**params)
    candidate.fit(X_train, y_train)

    predictions = np.maximum(candidate.predict(X_val), 0)
    mae = mean_absolute_error(y_val, predictions)

    name = f"XGBoost Tuned {i}"

    results.append({
        "Model": name,
        "Validation MAE": mae
    })

    print(f"Validation MAE: ${mae:,.2f}")

    if mae < best_mae:
        best_mae = mae
        best_model = candidate
        best_name = name

# Save optimization results
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("Validation MAE")

results_df.to_csv(
    "outputs/optimization_results.csv",
    index=False
)

print("\nOptimization Results:")
print(results_df.to_string(index=False))

print("\nSelected Model:", best_name)

# Retrain selected model using 2021-2024 data
final_train = pd.concat([train, validation])

final_model = clone(best_model)

final_model.fit(
    final_train[features],
    final_train[target]
)

# Final evaluation on unseen 2025 data
predictions = np.maximum(final_model.predict(X_test), 0)

mae = mean_absolute_error(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nFinal Test Results (2025)")
print(f"Model: {best_name}")
print(f"MAE: ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R2: {r2:.4f}")

# Save final metrics
pd.DataFrame([{
    "Model": best_name,
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2
}]).to_csv("outputs/final_metrics.csv", index=False)

# Save final model
joblib.dump(final_model, "models/best_model.joblib")

# Actual vs predicted prices
comparison = pd.DataFrame({
    "Actual Price": y_test.to_numpy(),
    "Predicted Price": predictions
})

comparison.to_csv(
    "outputs/test_predictions.csv",
    index=False
)

sample = comparison.sample(
    min(3000, len(comparison)),
    random_state=42
)

fig = px.scatter(
    sample,
    x="Actual Price",
    y="Predicted Price",
    opacity=0.5,
    title="Actual vs Predicted Property Prices"
)

limit = sample.max().max()

fig.add_shape(
    type="line",
    x0=0,
    y0=0,
    x1=limit,
    y1=limit,
    line=dict(color="red", dash="dash")
)

fig.write_html("outputs/actual_vs_predicted.html")

# SHAP explainability
print("\nGenerating SHAP analysis...")

preprocessor = final_model.named_steps["preprocessor"]
estimator = final_model.named_steps["model"]

X_sample = X_test.sample(
    min(200, len(X_test)),
    random_state=42
)

X_transformed = preprocessor.transform(X_sample)

if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

X_transformed = pd.DataFrame(
    X_transformed,
    columns=feature_names
)

if best_name == "Linear Regression":

    background = final_train[features].sample(
        min(100, len(final_train)),
        random_state=42
    )

    background = preprocessor.transform(background)

    if hasattr(background, "toarray"):
        background = background.toarray()

    explainer = shap.LinearExplainer(
        estimator, background
    )

else:
    explainer = shap.TreeExplainer(estimator)

shap_values = explainer(X_transformed)

# SHAP feature importance graph
shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.tight_layout()
plt.savefig(
    "outputs/shap_importance.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close()

# SHAP summary graph
shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.tight_layout()
plt.savefig(
    "outputs/shap_summary.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close()

print("\nModel evaluation completed successfully!")
