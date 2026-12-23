import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Assumed rates in rupees per sq.ft (for demo data only, not market rates)
RATES = {"Chennai": 8500, "Coimbatore": 5500, "Madurai": 4500, "Trichy": 4200,
         "Salem": 3800, "Erode": 3600, "Tiruppur": 4000, "Vellore": 3500,
         "Tirunelveli": 3300}
FEATURES = ["city", "area_sqft", "bedrooms", "bathrooms", "age_years", "parking"]
TARGET = "price_lakhs"


def sample_data(n=3000):
    rng = np.random.default_rng(42)
    city = rng.choice(list(RATES), n)
    bedrooms = rng.integers(1, 5, n)
    area = bedrooms * 450 + rng.integers(-100, 400, n)
    bathrooms = np.clip(bedrooms + rng.integers(-1, 2, n), 1, 4)
    age = rng.integers(0, 31, n)
    parking = rng.integers(0, 2, n)
    rate = np.array([RATES[c] for c in city])
    price = (area * rate * (1 - 0.012 * age) + bathrooms * 150000
             + parking * 300000) * rng.normal(1, 0.08, n) / 100000
    return pd.DataFrame(dict(zip(FEATURES + [TARGET],
        [city, area, bedrooms, bathrooms, age, parking, price.round(2)])))


@st.cache_resource
def train(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42)
    model = Pipeline([
        ("encode", ColumnTransformer(
            [("city", OneHotEncoder(handle_unknown="ignore"), ["city"])],
            remainder="passthrough")),
        ("forest", RandomForestRegressor(n_estimators=100, random_state=42)),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, r2_score(y_test, pred), mean_absolute_error(y_test, pred)


st.set_page_config(page_title="Tamil Nadu house price predictor", page_icon="🏠")
st.title("Tamil Nadu house price predictor")

file = st.sidebar.file_uploader("Use your own CSV (optional)", type="csv")
if file:
    df = pd.read_csv(file)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        st.error(f"Your CSV is missing these columns: {', '.join(sorted(missing))}")
        st.stop()
    df = df[FEATURES + [TARGET]].dropna()
else:
    df = sample_data()
    st.info("Using made-up sample data. Prices are for learning only.")

model, r2, mae = train(df)

left, right = st.columns(2)
city = left.selectbox("City", sorted(df["city"].unique()))
area = right.number_input("Area (sq.ft)", 300, 10000, 1200, step=50)
bedrooms = left.slider("Bedrooms", 1, 5, 2)
bathrooms = right.slider("Bathrooms", 1, 5, 2)
age = left.slider("Age of house (years)", 0, 30, 5)
parking = right.radio("Car parking", ["Yes", "No"], horizontal=True)

if st.button("Predict price", type="primary"):
    row = pd.DataFrame([[city, area, bedrooms, bathrooms, age,
                         int(parking == "Yes")]], columns=FEATURES)
    price = model.predict(row)[0]
    st.success(f"Estimated price: ₹ {price:,.2f} lakhs")

with st.expander("Model accuracy and data"):
    st.write(f"R² score: {r2:.3f}")
    st.write(f"Average error: ₹ {mae:.2f} lakhs")
    st.bar_chart(df.groupby("city")[TARGET].mean())
    st.dataframe(df.head(10))
