import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Predictor")
st.write("Passenger ki details bharkar survival probability dekhein.")

try:
    model = load_model()

    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Sex", ["Male", "Female"])
    age = st.slider("Age", 1, 80, 25)
    fare = st.number_input("Ticket Fare", min_value=0.0, value=32.0)

    if st.button("Predict Survival"):
        sex_value = 1 if sex == "Female" else 0

        input_data = pd.DataFrame([{
            "pclass": pclass,
            "sex": sex_value,
            "age": age,
            "fare": fare
        }])

        probability = model.predict_proba(input_data)[0][1]

        st.metric("Survival Probability", f"{probability * 100:.2f}%")

        if probability >= 0.5:
            st.success("Model prediction: Likely to survive")
        else:
            st.warning("Model prediction: Less likely to survive")

except Exception as e:
    st.error(f"Something went wrong: {e}")

st.caption("Educational project only. This prediction is not a guarantee of survival.")