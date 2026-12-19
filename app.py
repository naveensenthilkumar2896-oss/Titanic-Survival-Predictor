
import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Predictor")

st.write(
    "Discover whether a passenger would have survived "
    "the historic Titanic disaster using Machine Learning."
)

st.divider()

try:
    model = load_model()

    st.success("Machine Learning Model Loaded Successfully!")

    st.subheader("👤 Passenger Information")

    pclass = st.selectbox("Ticket Class", [1, 2, 3])

    sex = st.radio(
        "Gender",
        ["Female", "Male"],
        horizontal=True
    )

    age = st.slider("Passenger Age", 1, 80, 30)

    fare = st.slider("Ticket Fare", 0, 500, 30)

    if st.button("🔍 Predict Survival", use_container_width=True):

        sex_value = 1 if sex == "Female" else 0

        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

        st.divider()
        st.subheader("📊 Prediction Result")

        if prediction == 1:
            st.success("This passenger is predicted to SURVIVE!")
        else:
            st.error("This passenger is predicted NOT TO SURVIVE.")

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.1%}"
        )

    st.divider()

    st.subheader("ℹ️ About This Project")

    st.write(
        "This application uses a Decision Tree Classifier "
        "trained on the historical Titanic passenger dataset."
    )

    st.caption(
        "This is an educational Machine Learning project. "
        "Predictions are estimates based on historical data, "
        "not actual historical records or advice."
    )

except FileNotFoundError:
    st.error("Model file is missing. Please add model.joblib.")

except Exception as e:
    st.error(f"An error occurred: {e}")

