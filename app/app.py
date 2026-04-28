import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px

# ---------------------------------------------------
# Page configuration
# ---------------------------------------------------
st.set_page_config(
    page_title="Local Air Quality & Health Risk Dashboard",
    layout="wide"
)

# ---------------------------------------------------
# Load data and model
# ---------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("/Users/sandeepundurthi/Desktop/local-air-quality-dashboard/data/processed/air_quality_final.csv")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime")
    return df

@st.cache_resource
def load_model():
    with open("/Users/sandeepundurthi/Desktop/local-air-quality-dashboard/models/rf_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

df = load_data()
model = load_model()

if hasattr(model, "feature_names_in_"):
    feature_columns = list(model.feature_names_in_)
else:
    feature_columns = None

df = load_data()
model = load_model()

if hasattr(model, "feature_names_in_"):
    feature_columns = list(model.feature_names_in_)
else:
    st.error("Model does not contain feature names. Please retrain and save the model using a DataFrame.")
    st.stop()
# ------------------------------------------------
# Helper functions
# ---------------------------------------------------
def get_risk_category(pm):
    if pm <= 50:
        return "Good"
    elif pm <= 100:
        return "Moderate"
    elif pm <= 150:
        return "Unhealthy (Sensitive Groups)"
    elif pm <= 200:
        return "Unhealthy"
    elif pm <= 300:
        return "Very Unhealthy"
    return "Hazardous"

def get_health_advice(category):
    advice = {
        "Good": "Air quality is good. Safe for outdoor activities.",
        "Moderate": "Air quality is acceptable. Sensitive individuals should be cautious.",
        "Unhealthy (Sensitive Groups)": "Sensitive groups should limit outdoor exposure.",
        "Unhealthy": "Avoid prolonged outdoor activity.",
        "Very Unhealthy": "Stay indoors and reduce physical activity.",
        "Hazardous": "Health alert! Avoid going outside."
    }
    return advice.get(category, "")

def get_risk_color(category):
    colors = {
        "Good": "#2E8B57",
        "Moderate": "#DAA520",
        "Unhealthy (Sensitive Groups)": "#FF8C00",
        "Unhealthy": "#DC143C",
        "Very Unhealthy": "#8A2BE2",
        "Hazardous": "#800000"
    }
    return colors.get(category, "#808080")

def get_latest_record(data):
    return data.iloc[-1]

# ---------------------------------------------------
# Sidebar
# ---------------------------------------------------
st.sidebar.header("Dashboard Controls")

date_min = df["datetime"].min().date()
date_max = df["datetime"].max().date()

selected_dates = st.sidebar.date_input(
    "Select date range",
    value=(date_min, date_max),
    min_value=date_min,
    max_value=date_max
)

if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
    start_date, end_date = selected_dates
    filtered_df = df[
        (df["datetime"].dt.date >= start_date) &
        (df["datetime"].dt.date <= end_date)
    ].copy()
else:
    filtered_df = df.copy()

if filtered_df.empty:
    st.warning("No data available for the selected date range.")
    st.stop()

latest = get_latest_record(filtered_df)

# ---------------------------------------------------
# Title and description
# ---------------------------------------------------
st.title("Local Air Quality & Health Risk Dashboard")
st.markdown(
    """
    This dashboard analyzes historical air quality data, shows health risk levels,
    and provides short-term PM2.5 predictions using machine learning.
    """
)

# ---------------------------------------------------
# Key insights
# ---------------------------------------------------
st.subheader("Key Insights")
st.markdown("""
- PM2.5 levels show high variability with frequent sharp spikes.
- Pollution severity changes over time and may reflect seasonal and short-term environmental patterns.
- Weather-related features such as temperature, wind speed, pressure, and dew point influence PM2.5 levels.
- Health risk ranges from **Good** to **Hazardous**, showing the importance of timely monitoring and forecasting.
""")

# ---------------------------------------------------
# Current air quality snapshot
# ---------------------------------------------------
st.subheader("Current Air Quality Snapshot")

col1, col2, col3 = st.columns(3)
col1.metric("Latest PM2.5", f"{latest['pm2.5']:.2f}")
col2.metric("Temperature", f"{latest['TEMP']:.2f} °C")
col3.metric("Wind Speed", f"{latest['Iws']:.2f}")

st.markdown("### Current Risk Category")
st.markdown(
    f"""
    <div style="
        padding:12px;
        border-radius:10px;
        background-color:{get_risk_color(latest['risk_category'])};
        color:white;
        font-size:22px;
        font-weight:bold;
        text-align:center;">
        {latest['risk_category']}
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    f"""
    <div style="
        margin-top:12px;
        padding:12px;
        border-radius:10px;
        background-color:{get_risk_color(latest['risk_category'])};
        color:white;
        font-size:18px;">
        <b>Health Advice:</b> {latest['health_advice']}
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------
# PM2.5 trend chart
# ---------------------------------------------------
st.subheader("PM2.5 Trend Over Time")

fig_pm25 = px.line(
    filtered_df,
    x="datetime",
    y="pm2.5",
    title="PM2.5 Over Time"
)
st.plotly_chart(fig_pm25, use_container_width=True)

# ---------------------------------------------------
# Rolling average chart
# ---------------------------------------------------
st.subheader("PM2.5 with 24-Hour Rolling Average")

rolling_df = filtered_df.copy()
rolling_df["pm25_rolling_24"] = rolling_df["pm2.5"].rolling(24).mean()

fig_roll = px.line(
    rolling_df,
    x="datetime",
    y=["pm2.5", "pm25_rolling_24"],
    title="PM2.5 and 24-Hour Rolling Average"
)
st.plotly_chart(fig_roll, use_container_width=True)

# ---------------------------------------------------
# Feature comparison
# ---------------------------------------------------
st.subheader("Weather and Pollution Comparison")

feature_option = st.selectbox(
    "Choose a feature to compare with PM2.5",
    ["TEMP", "DEWP", "PRES", "Iws", "Is", "Ir"]
)

fig_feature = px.line(
    filtered_df,
    x="datetime",
    y=["pm2.5", feature_option],
    title=f"PM2.5 vs {feature_option}"
)
st.plotly_chart(fig_feature, use_container_width=True)

# ---------------------------------------------------
# Risk distribution
# ---------------------------------------------------
st.subheader("Health Risk Distribution")

risk_counts = filtered_df["risk_category"].value_counts().reset_index()
risk_counts.columns = ["risk_category", "count"]

risk_order = [
    "Good",
    "Moderate",
    "Unhealthy (Sensitive Groups)",
    "Unhealthy",
    "Very Unhealthy",
    "Hazardous"
]

risk_counts["risk_category"] = pd.Categorical(
    risk_counts["risk_category"],
    categories=risk_order,
    ordered=True
)
risk_counts = risk_counts.sort_values("risk_category")

fig_risk = px.bar(
    risk_counts,
    x="risk_category",
    y="count",
    title="Distribution of Risk Categories",
    color="risk_category",
    color_discrete_map={
        "Good": "#2E8B57",
        "Moderate": "#DAA520",
        "Unhealthy (Sensitive Groups)": "#FF8C00",
        "Unhealthy": "#DC143C",
        "Very Unhealthy": "#8A2BE2",
        "Hazardous": "#800000"
    }
)
st.plotly_chart(fig_risk, use_container_width=True)

# ---------------------------------------------------
# Model performance section
# ---------------------------------------------------
st.subheader("Model Performance")
st.markdown("""
- **Model Used:** Random Forest Regressor  
- **Target Variable:** PM2.5  
- **Evaluation Approach:** Time-based train-test split  
- **Metrics Used:** MAE and RMSE  
- This model was chosen because it captures non-linear relationships between weather, time-based features, and pollution history.
""")
st.write("Model expects these features:", feature_columns)
# ---------------------------------------------------
# Prediction section
# ---------------------------------------------------
st.subheader("Short-Term PM2.5 Prediction")
st.markdown("Enter the latest environmental conditions to predict PM2.5.")

c1, c2, c3 = st.columns(3)
dewp = c1.number_input("Dew Point (DEWP)", value=float(latest["DEWP"]))
temp = c2.number_input("Temperature (TEMP)", value=float(latest["TEMP"]))
pres = c3.number_input("Pressure (PRES)", value=float(latest["PRES"]))

c4, c5, c6 = st.columns(3)
iws = c4.number_input("Wind Speed (Iws)", value=float(latest["Iws"]))
snow = c5.number_input("Snow (Is)", value=float(latest["Is"]))
rain = c6.number_input("Rain (Ir)", value=float(latest["Ir"]))

c7, c8, c9 = st.columns(3)
hour = c7.number_input("Hour", min_value=0, max_value=23, value=int(latest["hour"]))
day = c8.number_input("Day", min_value=1, max_value=31, value=int(latest["day"]))
month = c9.number_input("Month", min_value=1, max_value=12, value=int(latest["month"]))

day_of_week = st.number_input(
    "Day of Week (0=Monday, 6=Sunday)",
    min_value=0,
    max_value=6,
    value=int(latest["day_of_week"])
)

lag1 = st.number_input("PM2.5 Lag 1", value=float(latest["pm2.5_lag_1"]))
lag2 = st.number_input("PM2.5 Lag 2", value=float(latest["pm2.5_lag_2"]))
lag3 = st.number_input("PM2.5 Lag 3", value=float(latest["pm2.5_lag_3"]))
roll3 = st.number_input("PM2.5 Rolling Mean (3)", value=float(latest["pm2.5_roll_mean_3"]))
roll6 = st.number_input("PM2.5 Rolling Mean (6)", value=float(latest["pm2.5_roll_mean_6"]))

# Find the exact cbwd dummy columns the model expects
cbwd_feature_cols = []
if feature_columns is not None:
    cbwd_feature_cols = [col for col in feature_columns if col.startswith("cbwd_")]

wind_options = ["baseline"] + [col.replace("cbwd_", "") for col in cbwd_feature_cols]

selected_wind = st.selectbox(
    "Wind Direction",
    options=wind_options,
    index=0
)

if st.button("Predict PM2.5"):
    # Start with ALL expected columns set to 0
    input_dict = {col: 0 for col in feature_columns}

    # Fill numeric features
    input_dict["DEWP"] = dewp
    input_dict["TEMP"] = temp
    input_dict["PRES"] = pres
    input_dict["Iws"] = iws
    input_dict["Is"] = snow
    input_dict["Ir"] = rain
    input_dict["hour"] = hour
    input_dict["day"] = day
    input_dict["month"] = month
    input_dict["day_of_week"] = day_of_week
    input_dict["pm2.5_lag_1"] = lag1
    input_dict["pm2.5_lag_2"] = lag2
    input_dict["pm2.5_lag_3"] = lag3
    input_dict["pm2.5_roll_mean_3"] = roll3
    input_dict["pm2.5_roll_mean_6"] = roll6

    # Set chosen wind dummy column
    if selected_wind != "baseline":
        selected_col = f"cbwd_{selected_wind}"
        if selected_col in input_dict:
            input_dict[selected_col] = 1

    # Create DataFrame in exact model column order
    input_data = pd.DataFrame([[input_dict[col] for col in feature_columns]], columns=feature_columns)

    predicted_pm25 = model.predict(input_data)[0]
    predicted_category = get_risk_category(predicted_pm25)
    predicted_advice = get_health_advice(predicted_category)

    st.markdown("## Prediction Result")
    r1, r2 = st.columns(2)
    r1.metric("Predicted PM2.5", f"{predicted_pm25:.2f}")
    r2.metric("Predicted Risk Level", predicted_category)

    st.markdown(
        f"""
        <div style="
            padding:12px;
            border-radius:10px;
            background-color:{get_risk_color(predicted_category)};
            color:white;
            font-size:20px;
            font-weight:bold;
            text-align:center;">
            {predicted_category}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.info(f"Health Advice: {predicted_advice}")



# ---------------------------------------------------
# Footer
# ---------------------------------------------------
st.markdown("---")
st.markdown("Built by Sandeep Undurthi | AI/ML Project")
