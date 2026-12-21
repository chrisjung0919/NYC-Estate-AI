
import pandas as pd
import numpy as np
import joblib


def load_model():
    return joblib.load("models/best_model.joblib")


def predict_price(model, property_data):

    input_df = pd.DataFrame([property_data])

    input_df = input_df[
        model.feature_names_in_.tolist()
    ]

    prediction = model.predict(input_df)[0]

    return float(np.maximum(prediction, 0))
