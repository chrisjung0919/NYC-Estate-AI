
import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path
from src.predict import load_model, predict_price

# Page configuration
st.set_page_config(
    page_title="NYC Estate AI",
    page_icon="🏙️",
    layout="wide"
)

# Load resources
@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def load_data():
    df = pd.read_csv(
        "data/processed/nyc_sales_cleaned.csv"
    )

    return df[
        df["BUILDING CLASS CATEGORY"].str.startswith(
            ("01 ", "02 ", "03 ")
        )
    ].copy()


model = get_model()
df = load_data()

boroughs = {
    1: "Manhattan",
    2: "Bronx",
    3: "Brooklyn",
    4: "Queens",
    5: "Staten Island"
}

df["BOROUGH NAME"] = df["BOROUGH"].map(boroughs)

# Sidebar
st.sidebar.title("🏙️ NYC Estate AI")
st.sidebar.caption("Real Estate Intelligence Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Price Predictor",
        "Market Trends",
        "Model Insights"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Data: NYC Department of Finance")
st.sidebar.caption("Historical sales: 2021–2025")
st.sidebar.caption("Developed by Christopher Jung")

# =====================================
# PAGE 1: OVERVIEW
# =====================================

if page == "Overview":

    st.title("NYC Estate AI")
    st.subheader(
        "Machine Learning for Real Estate Intelligence"
    )

    st.write(
        "Explore New York City's residential real estate "
        "market and estimate property prices using "
        "machine learning trained on historical sales."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Transactions", f"{len(df):,}")
    c2.metric("Boroughs", df["BOROUGH"].nunique())
    c3.metric(
        "Median Price",
        f"${df['SALE PRICE'].median():,.0f}"
    )
    c4.metric("Years of Data", 5)

    st.divider()

    st.subheader("Explore NYC Real Estate")

    borough_prices = (
        df.groupby("BOROUGH NAME")["SALE PRICE"]
        .median()
        .reset_index()
    )

    fig = px.bar(
        borough_prices,
        x="BOROUGH NAME",
        y="SALE PRICE",
        color="BOROUGH NAME",
        title="Median Residential Sale Price by Borough"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("About the Project")

    st.write(
        "NYC Estate AI compares Linear Regression, "
        "Random Forest, and XGBoost to estimate "
        "residential property sale prices."
    )

# =====================================
# PAGE 2: PRICE PREDICTOR
# =====================================

elif page == "Price Predictor":

    st.title("Property Price Predictor")

    st.write(
        "Enter property information to generate "
        "a machine learning price estimate."
    )

    col1, col2 = st.columns(2)

    with col1:

        borough = st.selectbox(
            "Borough",
            sorted(df["BOROUGH"].unique()),
            format_func=lambda x: boroughs[int(x)]
        )

        borough_data = df[df["BOROUGH"] == borough]

        neighborhood = st.selectbox(
            "Neighborhood",
            sorted(
                borough_data["NEIGHBORHOOD"].unique()
            )
        )

        neighborhood_data = borough_data[
            borough_data["NEIGHBORHOOD"] == neighborhood
        ]

        zip_code = st.selectbox(
            "ZIP Code",
            sorted(
                neighborhood_data["ZIP CODE"].unique()
            ),
            format_func=lambda x: str(int(x))
        )

        category = st.selectbox(
            "Property Type",
            sorted(
                df["BUILDING CLASS CATEGORY"].unique()
            )
        )

        residential_units = int(category[:2])

        st.write(
            f"Residential units: {residential_units}"
        )

    with col2:

        land_sqft = st.number_input(
            "Land Area (sqft)",
            min_value=100,
            max_value=100000,
            value=2500,
            step=100
        )

        gross_sqft = st.number_input(
            "Building Area (sqft)",
            min_value=100,
            max_value=50000,
            value=2000,
            step=100
        )

        sale_year = st.selectbox(
            "Sale Year",
            [2025, 2026, 2027]
        )

        year_built = st.number_input(
            "Year Built",
            min_value=1800,
            max_value=sale_year,
            value=1990
        )

        sale_month = st.selectbox(
            "Sale Month",
            list(range(1, 13))
        )

    st.divider()

    if st.button(
        "Predict Property Price",
        type="primary",
        use_container_width=True
    ):

        property_data = {
            "BOROUGH": borough,
            "NEIGHBORHOOD": neighborhood,
            "BUILDING CLASS CATEGORY": category,
            "ZIP CODE": zip_code,
            "RESIDENTIAL UNITS": residential_units,
            "LAND SQUARE FEET": land_sqft,
            "GROSS SQUARE FEET": gross_sqft,
            "BUILDING AGE": sale_year - year_built,
            "SALE YEAR": sale_year,
            "SALE MONTH": sale_month
        }

        prediction = predict_price(
            model,
            property_data
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Estimated Property Value",
            f"${prediction:,.0f}"
        )

        c2.metric(
            "Estimated Price per Sqft",
            f"${prediction / gross_sqft:,.0f}"
        )

        st.success("Prediction generated successfully.")

        if sale_year > 2025:
            st.warning(
                "This year is outside the historical "
                "dataset. Future price estimates have "
                "not been validated."
            )

    st.caption(
        "Estimates are for educational purposes "
        "and are not professional property appraisals."
    )

# =====================================
# PAGE 3: MARKET TRENDS
# =====================================

elif page == "Market Trends":

    st.title("NYC Real Estate Market Trends")

    selected_boroughs = st.multiselect(
        "Select Boroughs",
        sorted(df["BOROUGH NAME"].unique()),
        default=sorted(
            df["BOROUGH NAME"].unique()
        )
    )

    filtered = df[
        df["BOROUGH NAME"].isin(selected_boroughs)
    ]

    if filtered.empty:
        st.warning("Select at least one borough.")
        st.stop()

    trends = (
        filtered.groupby(
            ["SALE YEAR", "BOROUGH NAME"]
        )["SALE PRICE"]
        .median()
        .reset_index()
    )

    fig = px.line(
        trends,
        x="SALE YEAR",
        y="SALE PRICE",
        color="BOROUGH NAME",
        markers=True,
        title="Historical Median Sale Prices"
    )

    st.plotly_chart(fig, use_container_width=True)

    volume = (
        filtered.groupby(
            ["SALE YEAR", "BOROUGH NAME"]
        )
        .size()
        .reset_index(name="Transactions")
    )

    fig = px.bar(
        volume,
        x="SALE YEAR",
        y="Transactions",
        color="BOROUGH NAME",
        barmode="group",
        title="Annual Transaction Volume"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Approximate borough center coordinates
    coordinates = pd.DataFrame({
        "BOROUGH NAME": [
            "Manhattan", "Bronx", "Brooklyn",
            "Queens", "Staten Island"
        ],
        "Latitude": [
            40.7831, 40.8448, 40.6782,
            40.7282, 40.5795
        ],
        "Longitude": [
            -73.9712, -73.8648, -73.9442,
            -73.7949, -74.1502
        ]
    })

    map_data = (
        filtered.groupby("BOROUGH NAME")
        .agg(
            Median_Price=("SALE PRICE", "median"),
            Transactions=("SALE PRICE", "size")
        )
        .reset_index()
        .merge(coordinates, on="BOROUGH NAME")
    )

    fig = px.scatter_map(
        map_data,
        lat="Latitude",
        lon="Longitude",
        size="Transactions",
        color="Median_Price",
        hover_name="BOROUGH NAME",
        hover_data={
            "Median_Price": ":$,.0f",
            "Transactions": ":,",
            "Latitude": False,
            "Longitude": False
        },
        color_continuous_scale="Viridis",
        center={"lat": 40.7128, "lon": -73.95},
        size_max=45,
        zoom=9,
        height=600,
        map_style="open-street-map",
        title="NYC Borough Price Map"
    )

    fig.update_layout(
        margin=dict(l=0, r=0, t=50, b=0),
        coloraxis_colorbar=dict(
            title="Median Price",
            tickprefix="$"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Map markers represent borough-level "
        "statistics, not individual properties."
    )

# =====================================
# PAGE 4: MODEL INSIGHTS
# =====================================

elif page == "Model Insights":

    st.title("Machine Learning Model Insights")

    if Path("outputs/final_metrics.csv").exists():

        metrics = pd.read_csv(
            "outputs/final_metrics.csv"
        ).iloc[0]

        st.subheader(
            f"Selected Model: {metrics['Model']}"
        )

        st.caption("Evaluation on unseen 2025 data")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "MAE",
            f"${metrics['MAE']:,.0f}"
        )

        c2.metric(
            "RMSE",
            f"${metrics['RMSE']:,.0f}"
        )

        c3.metric(
            "R² Score",
            f"{metrics['R2']:.4f}"
        )

    if Path(
        "outputs/optimization_results.csv"
    ).exists():

        comparison = pd.read_csv(
            "outputs/optimization_results.csv"
        )

        st.subheader("Model Comparison")

        fig = px.bar(
            comparison,
            x="Model",
            y="Validation MAE",
            color="Model",
            title="Validation Error by Model"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

    if Path(
        "outputs/test_predictions.csv"
    ).exists():

        predictions = pd.read_csv(
            "outputs/test_predictions.csv"
        )

        sample = predictions.sample(
            min(3000, len(predictions)),
            random_state=42
        )

        fig = px.scatter(
            sample,
            x="Actual Price",
            y="Predicted Price",
            opacity=0.5,
            title="Actual vs Predicted Prices"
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

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()
    st.subheader("Explainable AI — SHAP")

    col1, col2 = st.columns(2)

    with col1:

        if Path("outputs/shap_importance.png").exists():
            st.image(
                "outputs/shap_importance.png",
                caption="Global Feature Importance"
            )

    with col2:

        if Path("outputs/shap_summary.png").exists():
            st.image(
                "outputs/shap_summary.png",
                caption="Feature Impact on Predictions"
            )

    st.write(
        "SHAP explains how individual features "
        "contribute to the model's predictions."
    )
