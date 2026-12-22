
# NYC Estate AI

An end-to-end machine learning platform for New York City residential property price prediction, interactive real estate analytics, and explainable AI.

## Overview

NYC Estate AI leverages historical property transactions from the NYC Department of Finance to estimate residential property values and analyze real estate market trends across all five boroughs.

The platform integrates data preprocessing, machine learning, hyperparameter optimization, model evaluation, explainable AI, and an interactive Streamlit application.

## Features

- AI-powered residential property price prediction
- Interactive real estate market dashboard
- Historical property price trends from 2021 to 2025
- Geographic visualization of all five NYC boroughs
- Linear Regression, Random Forest, and XGBoost comparison
- Hyperparameter tuning and model selection
- SHAP-based model explainability
- Actual versus predicted price visualization
- Chronological training, validation, and testing

## Dataset

Source: NYC Department of Finance

https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page

| Attribute | Details |
|---|---|
| Raw transactions | 432,264 |
| Cleaned transactions | 191,426 |
| Data period | 2021–2025 |
| Geographic coverage | Five NYC boroughs |
| Raw data files | 25 Excel files |
| Target variable | Property sale price |

The cleaned dataset contains residential transactions. Model training focuses specifically on one-, two-, and three-family homes.

## Machine Learning Pipeline

1. Data collection and integration
2. Data cleaning and preprocessing
3. Exploratory data analysis
4. Feature engineering
5. Missing value imputation
6. Categorical feature encoding
7. Model training and comparison
8. Hyperparameter optimization
9. Out-of-sample evaluation
10. SHAP explainability
11. Web application integration

## Machine Learning Models

| Model | Description |
|---|---|
| Linear Regression | Baseline regression model |
| Random Forest | Ensemble decision tree regression |
| XGBoost | Gradient-boosted decision tree regression |

Models are selected based on validation Mean Absolute Error (MAE).

## Training and Evaluation

A chronological data split is used to reduce temporal data leakage.

| Dataset | Period |
|---|---|
| Training | 2021–2023 |
| Validation | 2024 |
| Testing | 2025 |

The selected model is retrained using 2021–2024 data and evaluated on unseen 2025 transactions.

Evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

Evaluation results are available in the outputs directory and the Model Insights dashboard.

### Final Model Performance

Selected Model: Tuned XGBoost

| Metric | Result |
|---|---:|
| R² Score | 0.6742 |
| MAE | $290,331.06 |
| RMSE | $715,434.75 |

The selected model was retrained on 2021–2024
transactions and evaluated on unseen 2025 data,
explaining approximately 67.4% of the variation
in residential property sale prices.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to analyze how individual features contribute to model predictions.

Key input features include:

- Borough and neighborhood
- ZIP code
- Property type
- Residential units
- Land square footage
- Gross building square footage
- Building age
- Sale year and month

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy, OpenPyXL |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Data Visualization | Matplotlib, Plotly |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Version Control | Git, GitHub |

## Project Architecture

```text
Historical Property Data
          |
          v
Data Cleaning and Feature Engineering
          |
          v
Exploratory Data Analysis
          |
          v
Machine Learning Training
          |
          v
Optimization and Evaluation
          |
          v
Saved Machine Learning Model
          |
          v
Streamlit Web Application
```

## Project Structure

```text
NYC-Estate-AI/
├── .streamlit/
│   └── config.toml
├── data/
│   └── processed/
├── models/
│   └── best_model.joblib
├── outputs/
├── src/
│   ├── preprocess.py
│   ├── clean_data.py
│   ├── eda.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/chrisjung0919/NYC-Estate-AI.git
cd NYC-Estate-AI
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Limitations

- Predictions are limited to one-, two-, and three-family residential properties.
- Historical sales may not reflect current market conditions.
- Missing property attributes and unobserved factors may affect prediction accuracy.
- Predictions beyond the historical data period have not been validated.
- Estimates are intended for educational purposes and are not professional property appraisals.

## Future Improvements

- Integration with live real estate data
- Neighborhood-level geographic analytics
- Prediction uncertainty intervals
- Additional residential property categories
- Automated model retraining
- Advanced geospatial feature engineering

## Author

Christopher Jung

GitHub: https://github.com/chrisjung0919

## License

This project is licensed under the MIT License.
