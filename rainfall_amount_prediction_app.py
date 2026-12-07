
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Rainfall Amount Prediction",
    page_icon="🌧️",
    layout="wide"
)

DATA_FILE = Path("Weather_Data_BD.csv")
MODEL_FILE = Path("rainfall_regression_model.joblib")
RESULTS_FILE = Path("rainfall_regression_results.csv")

# RainToday is deliberately excluded because it is derived from the rainfall
# observation and would cause target leakage when predicting rainfall amount.
BASE_NUMERIC = [
    "Temp9am", "Temp3pm", "MinTemp", "MaxTemp",
    "Evaporation", "Sunshine", "WindGustSpeed",
    "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm",
    "Pressure9am", "Pressure3pm", "Cloud9am", "Cloud3pm"
]

CATEGORICAL = ["WindGustDir", "WindDir9am", "WindDir3pm"]


def prepare_data(raw):
    data = raw.copy()

    data["Date"] = pd.to_datetime(
        data["Date"], dayfirst=True, errors="coerce"
    )

    # Calendar variables from Date
    data["Year"] = data["Date"].dt.year
    data["Month"] = data["Date"].dt.month
    data["Day"] = data["Date"].dt.day
    data["DayOfYear"] = data["Date"].dt.dayofyear

    features = BASE_NUMERIC + CATEGORICAL + [
        "Year", "Month", "Day", "DayOfYear"
    ]

    data = data.dropna(subset=["Rainfall"])

    X = data[features].copy()
    y = data["Rainfall"].astype(float)

    return X, y


@st.cache_resource
def train_all_models():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Weather_Data_BD.csv was not found in the application folder."
        )

    raw = pd.read_csv(DATA_FILE)
    X, y = prepare_data(raw)

    # Chronological 80:20 split is used because weather observations are time ordered.
    split_index = int(len(X) * 0.80)

    X_train = X.iloc[:split_index].copy()
    X_test = X.iloc[split_index:].copy()
    y_train = y.iloc[:split_index].copy()
    y_test = y.iloc[split_index:].copy()

    numeric_features = BASE_NUMERIC + [
        "Year", "Month", "Day", "DayOfYear"
    ]

    numeric_pipeline_scaled = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    numeric_pipeline_unscaled = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocess_scaled = ColumnTransformer([
        ("num", numeric_pipeline_scaled, numeric_features),
        ("cat", categorical_pipeline, CATEGORICAL)
    ])

    preprocess_unscaled = ColumnTransformer([
        ("num", numeric_pipeline_unscaled, numeric_features),
        ("cat", categorical_pipeline, CATEGORICAL)
    ])

    models = {
        "Linear Regression": Pipeline([
            ("preprocess", preprocess_scaled),
            ("model", LinearRegression())
        ]),

        "Ridge Regression": Pipeline([
            ("preprocess", preprocess_scaled),
            ("model", Ridge(alpha=10.0))
        ]),

        "Elastic Net": Pipeline([
            ("preprocess", preprocess_scaled),
            ("model", ElasticNet(
                alpha=0.01,
                l1_ratio=0.5,
                max_iter=10000,
                random_state=42
            ))
        ]),

        "Decision Tree Ensemble - Random Forest": Pipeline([
            ("preprocess", preprocess_unscaled),
            ("model", RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
                min_samples_leaf=2
            ))
        ]),

        "Extra Trees": Pipeline([
            ("preprocess", preprocess_unscaled),
            ("model", ExtraTreesRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
                min_samples_leaf=2
            ))
        ]),

        "Gradient Boosting": Pipeline([
            ("preprocess", preprocess_unscaled),
            ("model", GradientBoostingRegressor(
                n_estimators=300,
                learning_rate=0.03,
                max_depth=3,
                loss="huber",
                random_state=42
            ))
        ]),

        "HistGradient Boosting": Pipeline([
            ("preprocess", preprocess_unscaled),
            ("model", HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=42
            ))
        ])
    }

    results = []
    fitted_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)

        pred = model.predict(X_test)
        pred = np.maximum(pred, 0.0)

        rmse = np.sqrt(mean_squared_error(y_test, pred))

        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": rmse,
            "R2": r2_score(y_test, pred)
        })

        fitted_models[name] = model

    results_df = pd.DataFrame(results).sort_values(
        by=["RMSE", "MAE"],
        ascending=[True, True]
    ).reset_index(drop=True)

    best_name = results_df.loc[0, "Model"]
    best_model = fitted_models[best_name]

    # Save the selected model for reuse.
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "features": BASE_NUMERIC + CATEGORICAL + [
                "Year", "Month", "Day", "DayOfYear"
            ]
        },
        MODEL_FILE
    )
    results_df.to_csv(RESULTS_FILE, index=False)

    return best_model, best_name, results_df, X_train, X_test, y_train, y_test


st.title("🌧️ Rainfall Amount Prediction System")
st.markdown(
    "Enter the available meteorological observations and the trained "
    "regression model will estimate **rainfall amount**."
)

st.info(
    "**Target:** Rainfall amount (numeric). "
    "The prediction is an estimated value in the same unit as the "
    "`Rainfall` column of `Weather_Data_BD.csv`."
)

try:
    with st.spinner("Training and evaluating regression models..."):
        (
            model,
            best_model_name,
            results,
            X_train,
            X_test,
            y_train,
            y_test
        ) = train_all_models()
except Exception as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("Model Information")
    st.write(f"**Selected model:** {best_model_name}")
    st.write("**Train/Test:** 80% / 20% chronological split")
    st.write("**Selection criterion:** Lowest RMSE")

    st.divider()
    st.subheader("Regression comparison")

    display_results = results.copy()
    for col in ["MAE", "RMSE", "R2"]:
        display_results[col] = display_results[col].round(4)

    st.dataframe(display_results, use_container_width=True)

st.subheader("Enter Meteorological Data")

st.caption(
    "Use the same units and conventions as the training CSV. "
    "Date is used to derive Year, Month, Day and Day-of-Year."
)

date = st.date_input(
    "Date",
    # value=pd.Timestamp("2017-01-01").date()
    value=pd.Timestamp.today().date()
)

col1, col2, col3 = st.columns(3)

with col1:
    temp9am = st.number_input("Temperature 9am", value=20.0, step=0.1)
    temp3pm = st.number_input("Temperature 3pm", value=25.0, step=0.1)
    mintemp = st.number_input("Minimum Temperature", value=15.0, step=0.1)
    maxtemp = st.number_input("Maximum Temperature", value=28.0, step=0.1)
    evaporation = st.number_input("Evaporation", min_value=0.0, value=5.0, step=0.1)

with col2:
    sunshine = st.number_input("Sunshine", min_value=0.0, value=7.0, step=0.1)
    windgustspeed = st.number_input("Wind Gust Speed", min_value=0.0, value=35.0, step=1.0)
    windspeed9am = st.number_input("Wind Speed 9am", min_value=0.0, value=10.0, step=1.0)
    windspeed3pm = st.number_input("Wind Speed 3pm", min_value=0.0, value=15.0, step=1.0)
    humidity9am = st.number_input("Humidity 9am (%)", min_value=0.0, max_value=100.0, value=70.0, step=1.0)

with col3:
    humidity3pm = st.number_input("Humidity 3pm (%)", min_value=0.0, max_value=100.0, value=55.0, step=1.0)
    pressure9am = st.number_input("Pressure 9am", value=1015.0, step=0.1)
    pressure3pm = st.number_input("Pressure 3pm", value=1012.0, step=0.1)
    cloud9am = st.number_input("Cloud 9am", min_value=0.0, max_value=9.0, value=4.0, step=1.0)
    cloud3pm = st.number_input("Cloud 3pm", min_value=0.0, max_value=9.0, value=4.0, step=1.0)

wind_options = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"
]

st.subheader("Wind Direction")

d1, d2, d3 = st.columns(3)

with d1:
    windgustdir = st.selectbox("Wind Gust Direction", wind_options, index=6)

with d2:
    winddir9am = st.selectbox("Wind Direction 9am", wind_options, index=0)

with d3:
    winddir3pm = st.selectbox("Wind Direction 3pm", wind_options, index=6)

st.divider()

if st.button(
    "🌧️ Predict Rainfall Amount",
    type="primary",
    use_container_width=True
):
    input_df = pd.DataFrame([{
        "Temp9am": temp9am,
        "Temp3pm": temp3pm,
        "MinTemp": mintemp,
        "MaxTemp": maxtemp,
        "Evaporation": evaporation,
        "Sunshine": sunshine,
        "WindGustSpeed": windgustspeed,
        "WindSpeed9am": windspeed9am,
        "WindSpeed3pm": windspeed3pm,
        "Humidity9am": humidity9am,
        "Humidity3pm": humidity3pm,
        "Pressure9am": pressure9am,
        "Pressure3pm": pressure3pm,
        "Cloud9am": cloud9am,
        "Cloud3pm": cloud3pm,
        "WindGustDir": windgustdir,
        "WindDir9am": winddir9am,
        "WindDir3pm": winddir3pm,
        "Year": pd.Timestamp(date).year,
        "Month": pd.Timestamp(date).month,
        "Day": pd.Timestamp(date).day,
        "DayOfYear": pd.Timestamp(date).dayofyear
    }])

    prediction = float(model.predict(input_df)[0])
    prediction = max(0.0, prediction)

    st.success(
        f"### 🌧️ Predicted Rainfall: **{prediction:.2f}**"
    )

    st.metric(
        "Predicted Rainfall Amount",
        f"{prediction:.2f}"
    )

    with st.expander("View input values"):
        st.dataframe(input_df, use_container_width=True)

st.divider()

st.subheader("Model Performance on Test Data")
st.dataframe(
    results.style.format({
        "MAE": "{:.4f}",
        "RMSE": "{:.4f}",
        "R2": "{:.4f}"
    }),
    use_container_width=True
)

st.caption(
    "Note: RainToday is intentionally not requested as an input because "
    "it is derived from rainfall and would leak target information into the "
    "rainfall-amount prediction model."
)
