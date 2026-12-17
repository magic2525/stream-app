"""
Titanic Survival Predictor - Streamlit app (InternCircle Project 05).

An educational web app that loads a saved scikit-learn Decision Tree
(model.joblib, trained in Project 4) and shows a live survival probability.

Run locally:  streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Must match the column order used when the model was trained (see train_model.py).
FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = Path(__file__).parent / "model.joblib"

# Sensible limits, taken from the real range of the Titanic data.
AGE_MIN, AGE_MAX, AGE_DEFAULT = 1, 80, 30
FARE_MIN, FARE_MAX, FARE_DEFAULT = 0, 520, 30

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")


@st.cache_resource
def load_model():
    """Load the model once and reuse it, so it is not reloaded on every click."""
    return joblib.load(MODEL_PATH)


def validate_inputs(pclass, sex, age, fare):
    """Return a friendly error message if an input is invalid, else None."""
    if pclass not in (1, 2, 3):
        return "Ticket class must be 1, 2 or 3."
    if sex not in ("female", "male"):
        return "Please choose female or male."
    if not (AGE_MIN <= age <= AGE_MAX):
        return f"Age must be between {AGE_MIN} and {AGE_MAX}."
    if not (FARE_MIN <= fare <= FARE_MAX):
        return f"Fare must be between {FARE_MIN} and {FARE_MAX}."
    return None


# ---------- Page header ----------
st.title("🚢 Would this passenger have survived?")
st.write("An educational model trained on the Titanic passenger list. "
         "Set the passenger details below and press **Predict**.")

# ---------- Inputs ----------
col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Ticket class", [1, 2, 3],
                          help="1 = first class, 2 = second, 3 = third")
with col2:
    sex = st.radio("Sex", ["female", "male"], horizontal=True)

age = st.slider("Age (years)", AGE_MIN, AGE_MAX, AGE_DEFAULT)
fare = st.slider("Fare paid (£)", FARE_MIN, FARE_MAX, FARE_DEFAULT)

# ---------- Prediction ----------
if st.button("Predict", type="primary"):
    problem = validate_inputs(pclass, sex, age, fare)
    if problem:
        st.warning(problem)
        st.stop()

    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Run `python train_model.py` to create model.joblib, "
                 "then restart the app.")
        st.stop()
    except Exception:
        st.error("The model file could not be loaded. It may have been saved with a different "
                 "scikit-learn version. Re-run `python train_model.py` and try again.")
        st.stop()

    # One-row DataFrame in the SAME column order as training.
    row = pd.DataFrame([[pclass, 1 if sex == "female" else 0, age, fare]], columns=FEATURES)

    try:
        chance = float(model.predict_proba(row)[0][1])
    except Exception:
        st.error("Something went wrong while making the prediction. Please check the inputs "
                 "and try again.")
        st.stop()

    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.progress(chance)
    if chance >= 0.5:
        st.success("The model predicts this passenger **would likely have survived**.")
    else:
        st.info("The model predicts this passenger **would likely not have survived**.")

    with st.expander("What did the model see?"):
        st.dataframe(row.rename(columns={"pclass": "Class", "sex": "Sex (1=female, 0=male)",
                                         "age": "Age", "fare": "Fare"}),
                     hide_index=True)

# ---------- About ----------
st.divider()
st.caption(
    "**About this model:** a Decision Tree (max depth 4) built with scikit-learn. It learned from "
    "714 Titanic passengers with known age and reached about 80% accuracy on passengers it had not "
    "seen. This is a learning exercise that describes a historical dataset. It is not advice and "
    "no personal data is collected."
)
