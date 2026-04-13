import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Ecommerce Sales Predictor", layout="centered")
st.title("Ecommerce Sales Prediction")


@st.cache_resource
def load_model():
    with open("sales_model_lin_reg.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

st.subheader("Enter Order Details")

product_category = st.selectbox(
    "Product Category",
    ["Beauty", "Electronics", "Home", "Fashion", "Sports"]
)

customer_segment = st.selectbox(
    "Customer Segment",
    ["Regular", "Prime", "Business"]
)

payment_method = st.selectbox(
    "Payment Method",
    ["UPI", "Card", "Wallet", "NetBanking"]
)

units_sold = st.number_input(
    "Units Sold",
    min_value=1,
    max_value=50,
    value=5
)

discount_pct = st.slider(
    "Discount Percentage",
    min_value=0,
    max_value=50,
    value=10
)

ad_spend = st.number_input(
    "Advertisement Spend",
    min_value=0.0,
    value=3000.0,
    step=100.0
)

customer_rating = st.slider(
    "Customer Rating",
    min_value=1.0,
    max_value=5.0,
    value=4.2,
    step=0.1
)

returns_count = st.number_input(
    "Returns Count",
    min_value=0,
    max_value=20,
    value=0
)

is_festival_season = st.selectbox(
    "Festival Season",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)


st.markdown("---")

if st.button("Predict Sales Amount"):
    input_df = pd.DataFrame([{
        "product_category": product_category,
        "customer_segment": customer_segment,
        "payment_method": payment_method,
        "units_sold": units_sold,
        "discount_pct": discount_pct,
        "ad_spend": ad_spend,
        "customer_rating": customer_rating,
        "returns_count": returns_count,
        "is_festival_season": is_festival_season
    }])

    prediction = model.predict(input_df)[0]

    st.success(f" Predicted Sales Amount: ₹ {prediction:.2f}")