"""
app.py
------
Streamlit web application for the Car Price Prediction project.

Run with:
    streamlit run app.py
"""

import os
import sys
import time
from datetime import datetime

import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import CarPricePredictor  # noqa: E402
from utils import model_path  # noqa: E402

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Custom CSS for a polished, professional look
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        color: #1B2A41;
        margin-bottom: 0;
    }
    .subtitle {
        font-size: 1.05rem;
        color: #5C6B7A;
        margin-top: 0;
        margin-bottom: 1.5rem;
    }
    .price-box {
        background: linear-gradient(135deg, #2E86AB 0%, #1B4965 100%);
        padding: 1.6rem;
        border-radius: 14px;
        color: white;
        text-align: center;
        margin-top: 1rem;
    }
    .price-box h1 {
        font-size: 2.6rem;
        margin: 0.2rem 0;
        color: white;
    }
    .metric-card {
        background-color: #F4F7FA;
        border-radius: 10px;
        padding: 0.9rem;
        text-align: center;
        border: 1px solid #E1E8ED;
    }
    div.stButton > button:first-child {
        background-color: #2E86AB;
        color: white;
        font-weight: 700;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        border: none;
    }
    div.stButton > button:first-child:hover {
        background-color: #1B4965;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Load model (cached so it only loads once per session)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained model...")
def load_predictor():
    return CarPricePredictor()


def artifacts_exist() -> bool:
    return all(
        os.path.exists(model_path(f))
        for f in ["model.pkl", "scaler.pkl", "label_encoders.pkl", "feature_columns.pkl"]
    )


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown('<p class="main-title">🚗 Car Price Prediction</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Estimate the fair resale value of a used car using a '
    "machine learning model trained on historical sales data.</p>",
    unsafe_allow_html=True,
)

if not artifacts_exist():
    st.error(
        "⚠️ Trained model artifacts not found. Please run "
        "`python src/train_model.py` first to train and save the model."
    )
    st.stop()

predictor = load_predictor()

# --------------------------------------------------------------------------
# Sidebar — user inputs
# --------------------------------------------------------------------------
st.sidebar.header("🔧 Car Details")

brand_options = sorted(predictor.encoders["brand"].classes_.tolist())
fuel_options = sorted(predictor.encoders["fuel"].classes_.tolist())
seller_options = sorted(predictor.encoders["seller_type"].classes_.tolist())
transmission_options = sorted(predictor.encoders["transmission"].classes_.tolist())
owner_options = sorted(predictor.encoders["owner"].classes_.tolist())

if "reset_counter" not in st.session_state:
    st.session_state.reset_counter = 0

suffix = f"_{st.session_state.reset_counter}"

brand = st.sidebar.selectbox("🏷️ Brand", brand_options, key=f"brand{suffix}")
model_name = st.sidebar.text_input(
    "🚘 Model (for display only)", value="Swift", key=f"model{suffix}"
)
fuel = st.sidebar.selectbox("⛽ Fuel Type", fuel_options, key=f"fuel{suffix}")
transmission = st.sidebar.selectbox(
    "⚙️ Transmission", transmission_options, key=f"transmission{suffix}"
)
seller_type = st.sidebar.selectbox("🧑‍💼 Seller Type", seller_options, key=f"seller{suffix}")
owner = st.sidebar.selectbox("👤 Owner", owner_options, key=f"owner{suffix}")

year = st.sidebar.slider(
    "📅 Year of Purchase", min_value=2000, max_value=2026, value=2019, key=f"year{suffix}"
)
mileage = st.sidebar.number_input(
    "⛽ Mileage (kmpl)", min_value=5.0, max_value=35.0, value=18.5, step=0.1, key=f"mileage{suffix}"
)
engine = st.sidebar.number_input(
    "🔧 Engine (CC)", min_value=600, max_value=4000, value=1200, step=10, key=f"engine{suffix}"
)
max_power = st.sidebar.number_input(
    "💪 Max Power (bhp)", min_value=30.0, max_value=400.0, value=85.0, step=0.5, key=f"power{suffix}"
)
seats = st.sidebar.selectbox("💺 Seats", [2, 4, 5, 6, 7, 8], index=2, key=f"seats{suffix}")
km_driven = st.sidebar.number_input(
    "🛣️ Driven Kilometers", min_value=0, max_value=500000, value=45000, step=500, key=f"km{suffix}"
)

col_predict, col_reset = st.sidebar.columns(2)
predict_clicked = col_predict.button("🔮 Predict Price", use_container_width=True)
reset_clicked = col_reset.button("♻️ Reset", use_container_width=True)

if reset_clicked:
    st.session_state.reset_counter += 1
    st.rerun()

# --------------------------------------------------------------------------
# Main panel
# --------------------------------------------------------------------------
left, right = st.columns([1.3, 1])

with left:
    st.subheader("📋 Selected Configuration")
    st.write(
        f"**{brand} {model_name}** · {year} · {fuel} · {transmission} · "
        f"{seller_type} · {owner}"
    )

    config_cols = st.columns(4)
    config_cols[0].markdown(
        f'<div class="metric-card"><b>Mileage</b><br>{mileage} kmpl</div>',
        unsafe_allow_html=True,
    )
    config_cols[1].markdown(
        f'<div class="metric-card"><b>Engine</b><br>{engine} CC</div>',
        unsafe_allow_html=True,
    )
    config_cols[2].markdown(
        f'<div class="metric-card"><b>Power</b><br>{max_power} bhp</div>',
        unsafe_allow_html=True,
    )
    config_cols[3].markdown(
        f'<div class="metric-card"><b>KM Driven</b><br>{km_driven:,}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    if predict_clicked:
        # --- Input validation ---
        errors = []
        if year > 2026:
            errors.append("Year of purchase cannot be in the future.")
        if km_driven < 0:
            errors.append("Driven kilometers cannot be negative.")
        if engine <= 0 or max_power <= 0:
            errors.append("Engine and Max Power must be positive values.")

        if errors:
            for e in errors:
                st.error(f"❌ {e}")
        else:
            raw_input = {
                "brand": brand,
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "seats": seats,
            }

            with st.spinner("Running model inference..."):
                time.sleep(0.3)
                result = predictor.predict(raw_input)

            st.success("✅ Prediction generated successfully!")

            st.markdown(
                f"""
                <div class="price-box">
                    <div>Estimated Resale Price</div>
                    <h1>{result['formatted_price']}</h1>
                    <div>≈ ₹{result['predicted_price']:,.0f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            info_cols = st.columns(3)
            info_cols[0].metric("Model Used", result["model_used"])
            info_cols[1].metric("Prediction Time", f"{result['prediction_time_ms']} ms")
            info_cols[2].metric("Generated At", datetime.now().strftime("%H:%M:%S"))

            car_age = 2026 - year
            if car_age <= 3:
                confidence_msg = "🟢 High confidence — recent model year with typical usage patterns."
            elif car_age <= 8:
                confidence_msg = "🟡 Moderate confidence — mid-age vehicle, price can vary with condition."
            else:
                confidence_msg = "🟠 Lower confidence — older vehicle, actual price depends heavily on condition."
            st.info(confidence_msg)
    else:
        st.info("👈 Fill in the car details in the sidebar and click **Predict Price**.")

with right:
    st.subheader("📊 Model Insights")
    fig_dir = os.path.join(os.path.dirname(__file__), "notebooks", "figures")

    tabs = st.tabs(["Comparison", "Feature Importance", "Residuals"])
    with tabs[0]:
        path = os.path.join(fig_dir, "model_comparison.png")
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.warning("Run train_model.py to generate this chart.")
    with tabs[1]:
        path = os.path.join(fig_dir, "feature_importance.png")
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.warning("Run train_model.py to generate this chart.")
    with tabs[2]:
        path = os.path.join(fig_dir, "residuals_and_prediction.png")
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.warning("Run train_model.py to generate this chart.")

st.markdown("---")
st.caption(
    "Built with Streamlit & Scikit-learn · Car Price Prediction Project · "
    "For educational/portfolio purposes only. Predictions are estimates, not valuations."
)
