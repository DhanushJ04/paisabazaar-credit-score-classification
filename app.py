
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------
# Load model and dataset
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("paisabazaar_best_model.joblib")


@st.cache_data
def load_dataset():
    return pd.read_csv("dataset/dataset-2.csv")


model = load_model()
df = load_dataset()

# --------------------------------
# Page configuration
# --------------------------------

st.set_page_config(
    page_title="Credit Score Predictor",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Credit Score Prediction")
st.write(
    "Enter customer details below to predict their credit score."
)

st.info(
    "This application provides an ML-based prediction, "
    "not an official credit score."
)

# --------------------------------
# Create input form
# --------------------------------

feature_names = list(model.feature_names_in_)

# Exclude features calculated automatically
derived_features = [
    "Debt_to_Income_Ratio",
    "EMI_to_Income_Ratio",
    "Investment_to_Income_Ratio"
]

input_features = [
    col for col in feature_names
    if col not in derived_features
]

user_inputs = {}

with st.form("credit_score_form"):

    st.subheader("Customer Financial Details")

    columns = st.columns(2)

    for i, feature in enumerate(input_features):

        with columns[i % 2]:

            if pd.api.types.is_numeric_dtype(df[feature]):

                default_value = df[feature].median()

                if pd.isna(default_value):
                    default_value = 0

                if pd.api.types.is_integer_dtype(df[feature]):
                    user_inputs[feature] = st.number_input(
                        feature.replace("_", " "),
                        value=int(default_value),
                        step=1
                    )
                else:
                    user_inputs[feature] = st.number_input(
                        feature.replace("_", " "),
                        value=float(default_value),
                        format="%.4f"
                    )

            else:
                options = (
                    df[feature]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                options.sort()

                default_value = str(df[feature].mode().iloc[0])

                if default_value not in options:
                    options.insert(0, default_value)

                user_inputs[feature] = st.selectbox(
                    feature.replace("_", " "),
                    options,
                    index=options.index(default_value)
                )

    submitted = st.form_submit_button(
        "Predict Credit Score",
        use_container_width=True
    )

# --------------------------------
# Prediction
# --------------------------------

if submitted:

    input_df = pd.DataFrame([user_inputs])

    # Create the same engineered features used during training
    input_df["Debt_to_Income_Ratio"] = (
        input_df["Outstanding_Debt"] /
        input_df["Annual_Income"].clip(lower=1)
    )

    input_df["EMI_to_Income_Ratio"] = (
        input_df["Total_EMI_per_month"] /
        input_df["Monthly_Inhand_Salary"].clip(lower=1)
    )

    input_df["Investment_to_Income_Ratio"] = (
        input_df["Amount_invested_monthly"] /
        input_df["Monthly_Inhand_Salary"].clip(lower=1)
    )

    input_df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # Match the exact feature order expected by the model
    input_df = input_df[feature_names]

    try:
        prediction = model.predict(input_df)[0]

        st.divider()
        st.subheader("Prediction Result")

        if prediction == "Good":
            st.success("Predicted Credit Score: GOOD")
        elif prediction == "Standard":
            st.warning("Predicted Credit Score: STANDARD")
        else:
            st.error("Predicted Credit Score: POOR")

    except Exception as e:
        st.error(f"Prediction error: {e}")
