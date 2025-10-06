# Import libraries
import streamlit as st  # For building the web app
import pandas as pd  # For data handling
import joblib  # To load the saved model
import matplotlib.pyplot as plt  # For charts in app
import numpy as np  # For potential NaN handling

# Load the saved model and scaler with error handling
try:
    model = joblib.load('house_model.pkl')
    scaler = joblib.load('scaler.pkl')
except FileNotFoundError:
    st.error("Model or scaler files not found. Please run train_model.py first!")
    st.stop()

# App title and description
st.title("Unique House Price Predictor")
st.write("Enter house details below to predict the price (in $100,000s). Built with a Random Forest model for high accuracy!")

# Instructions for better UX
st.write("**Instructions**: Adjust the sliders to input house features (e.g., Median Income in $10,000s). Click 'Predict Price' to see the result. Choose your preferred currency and set the exchange rate. Feature importance shows what affects the price most.")

# Step 1: User inputs (sliders with ranges based on California housing dataset)
med_inc = st.slider("Median Income (in $10,000s)", min_value=0.0, max_value=15.0, value=3.0, step=0.1,
                    help="Higher values indicate wealthier areas, often correlating with higher prices.")
house_age = st.slider("House Age (years)", min_value=1, max_value=52, value=25,
                      help="Age of the house in years; older homes may have different value trends.")
ave_rooms = st.slider("Average Rooms", min_value=1.0, max_value=10.0, value=5.0, step=0.1,
                      help="Average number of rooms per household.")
ave_bedrms = st.slider("Average Bedrooms", min_value=0.5, max_value=5.0, value=1.0, step=0.1,
                       help="Average number of bedrooms per household.")
population = st.slider("Population in Block", min_value=1, max_value=35000, value=1000,
                       help="Population of the block; higher values may indicate urban areas.")
ave_occup = st.slider("Average Occupancy", min_value=0.5, max_value=6.0, value=2.5, step=0.1,
                      help="Average number of household occupants.")
latitude = st.slider("Latitude", min_value=32.0, max_value=42.0, value=37.0, step=0.1,
                     help="Geographic latitude; affects price based on location.")
longitude = st.slider("Longitude", min_value=-124.0, max_value=-114.0, value=-120.0, step=0.1,
                      help="Geographic longitude; affects price based on location.")

# Step 2: Prepare input data as a DataFrame with feature names
input_data = pd.DataFrame({
    'MedInc': [med_inc],
    'HouseAge': [house_age],
    'AveRooms': [ave_rooms],
    'AveBedrms': [ave_bedrms],
    'Population': [population],
    'AveOccup': [ave_occup],
    'Latitude': [latitude],
    'Longitude': [longitude]
})

# Validate input ranges (optional robustness)
if any(input_data[col][0] < input_data[col].min() or input_data[col][0] > input_data[col].max() for col in input_data.columns):
    st.warning("Some inputs are at extreme values. Results may be less accurate.")
    # Proceed anyway, as sliders enforce limits

# Scale the input with the fitted scaler
try:
    scaled_input = scaler.transform(input_data)
except ValueError as e:
    st.error(f"Scaling failed: {str(e)}. Ensure input ranges match training data.")
    st.stop()

# Step 3: Predict and display with loading spinner for better UX
currency = st.selectbox("Select Currency", ["USD ($)", "INR (₹)"], key="currency_select")
exchange_rate = st.slider("Exchange Rate (INR per USD)", min_value=80.0, max_value=90.0, value=84.0, step=0.1,
                         help="Adjust this to the current USD to INR exchange rate for accurate conversion.")

if st.button("Predict Price"):
    with st.spinner("Calculating prediction..."):
        try:
            prediction = model.predict(scaled_input)[0] * 100000  # Price in dollars

            # Convert to INR if selected
            if currency == "INR (₹)":
                prediction_inr = prediction * exchange_rate
                st.success(f"Predicted Price: ₹{prediction_inr:,.2f}")
            else:  # USD
                st.success(f"Predicted Price: ${prediction:,.2f}")

            # Feature importance chart with improved display
            st.write("**Model Insights**: Feature importance shows which factors most affect the price.")
            fig, ax = plt.subplots(figsize=(8, 5))  # Increased size for clarity
            importances = pd.Series(model.feature_importances_, index=input_data.columns)
            importances.sort_values().plot(kind='barh', ax=ax)
            ax.set_title('Feature Importances')
            plt.tight_layout()  # Adjust layout to prevent overlap
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Prediction failed: {str(e)}")

# Add footer
st.write("**Project by Hrushikesh R. Rajput**. Powered by Random Forest for superior accuracy compared to basic models.")