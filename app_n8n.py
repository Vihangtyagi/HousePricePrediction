# HOUSE PRICE WEBSITE WITH STREAMLIT AND N8N
# Install first: python -m pip install -r requirements.txt
# Run with:      python -m streamlit run app_n8n.py
# Keep Bengaluru_House_Data.csv in the same folder as this file.

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

number_columns = ["area", "bedrooms", "bath", "balcony"]
text_columns = ["location", "area_type"]
features = number_columns + text_columns

# The Production URL from the n8n Webhook node
N8N_URL = "http://127.0.0.1:5678/webhook/house-price"


# ---------- STEP 1: Load and clean the data ----------
def clean_area(text):
    """Turn '1200' into 1200 and '1000 - 1200' into the average, 1100."""
    try:
        parts = [float(part) for part in str(text).split("-")]
        return sum(parts) / len(parts)
    except ValueError:
        return None


def load_data():
    data = pd.read_csv("Bengaluru_House_Data.csv").drop_duplicates()
    data["bedrooms"] = pd.to_numeric(
        data["size"].str.split().str[0], errors="coerce"
    )
    data["area"] = pd.to_numeric(data["total_sqft"].apply(clean_area))

    # Remove extra spaces, so "Hebbal " and "Hebbal" count as one place
    for column in text_columns:
        data[column] = data[column].str.split().str.join(" ")

    data = data[features + ["price"]].dropna()
    data = data[data["area"] / data["bedrooms"] >= 300]
    data = data[data["area"].between(300, 5000)]

    # Locations with fewer than 10 houses become "Other"
    counts = data["location"].map(data["location"].value_counts())
    data["location"] = data["location"].where(counts >= 10, "Other")
    return data


# ---------- STEP 2: Train the model ----------
def make_model():
    # The model can't read text, so each location and area type
    # becomes its own column of 0s and 1s.
    text_to_numbers = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), text_columns),
        remainder="passthrough",
    )
    forest = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=2, max_features=0.3,
        random_state=42, n_jobs=-1,
    )
    # Learning from log(price) stops a few very expensive houses
    # from controlling the whole model.
    return TransformedTargetRegressor(
        make_pipeline(text_to_numbers, forest),
        func=np.log, inverse_func=np.exp,
    )


# Streamlit runs this whole file again on every click.
# cache_resource makes it train only once and remember the model.
@st.cache_resource
def train_model():
    data = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        data[features], data["price"], test_size=0.2, random_state=42
    )
    model = make_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    average_error = mean_absolute_error(y_test, predictions)
    middle_error = median_absolute_error(y_test, predictions)

    locations = sorted(data["location"].unique())
    area_types = sorted(data["area_type"].unique())
    return model, average_error, middle_error, locations, area_types


# ---------- Send the result to n8n ----------
def send_to_n8n(details):
    """Return True if n8n received the details, otherwise False."""
    try:
        reply = requests.post(N8N_URL, json=details, timeout=10)
        return reply.ok
    except requests.RequestException:
        return False


# ---------- STEP 3: Build the page ----------
st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 Bengaluru House Price Predictor")
st.write("Enter the house details and click the button.")

model, average_error, middle_error, locations, area_types = train_model()

left, right = st.columns(2)
location = left.selectbox("Location", locations, index=locations.index("Whitefield"))
area_type = right.selectbox(
    "Area type", area_types, index=area_types.index("Super built-up Area")
)
area = left.number_input("Area (sq ft)", 300, 5000, 1200, step=50)
bedrooms = right.number_input("Bedrooms", 1, 6, 2)
bath = left.number_input("Bathrooms", 1, 6, 2)
balcony = right.number_input("Balconies", 0, 3, 1)


# ---------- STEP 4: Predict when the button is clicked ----------
if st.button("Predict price", type="primary"):
    if area / bedrooms < 300:
        st.warning("That area is too small for this many bedrooms.")
    else:
        house = pd.DataFrame(
            [[area, bedrooms, bath, balcony, location, area_type]],
            columns=features,
        )
        price = model.predict(house)[0]
        st.success(f"Predicted price: ₹{price:.2f} lakhs")
        st.caption(
            f"Half of the test predictions were within {middle_error:.0f} lakhs. "
            f"The average error is {average_error:.0f} lakhs."
        )

        sent = send_to_n8n({
            "area": area,
            "bedrooms": bedrooms,
            "bath": bath,
            "balcony": balcony,
            "price": round(float(price), 2),
        })
        if sent:
            st.info("Saved in n8n.")
        else:
            st.warning("Price is ready, but n8n is not connected.")

st.divider()
st.caption("Student project using a Kaggle dataset. Not for real buying decisions.")
