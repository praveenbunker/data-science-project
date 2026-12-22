
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Movie Popularity Prediction",
    page_icon="🎬",
    layout="wide"
)

# ---------------- MODEL LOADING ----------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "movie_model.pkl"

@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}"
        )

    package = joblib.load(MODEL_PATH)

    model = package["model"]
    feature_columns = list(package["feature_columns"])
    genres = package["genres"]
    languages = package["languages"]

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Duplicate feature columns found in model package.")

    return model, feature_columns, genres, languages

try:
    model, feature_columns, genres, languages = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #bbbbbb;
    margin-bottom: 35px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">🎬 Movie Popularity Prediction</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Predict Movie Popularity Using Machine Learning</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- INPUT FORM ----------------
st.header("🎥 Enter Movie Details")

with st.form("movie_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        release_year = st.number_input(
            "Release Year",
            min_value=1900,
            max_value=2100,
            value=2024,
            step=1
        )

        release_month = st.selectbox(
            "Release Month",
            list(range(1, 13)),
            index=0
        )

        vote_count = st.number_input(
            "Vote Count",
            min_value=0,
            value=2400,
            step=100
        )

    with col2:
        vote_average = st.slider(
            "Vote Average",
            min_value=0.0,
            max_value=10.0,
            value=7.0,
            step=0.1
        )

        language = st.selectbox(
            "Original Language",
            languages
        )

    selected_genres = st.multiselect(
        "Select Movie Genres",
        genres,
        default=genres[:min(3, len(genres))]
    )

    predict_button = st.form_submit_button(
        "🚀 Predict Movie Popularity"
    )

# ---------------- PREDICTION ----------------
if predict_button:

    try:
        # Start with all model features set to zero
        input_data = {
            column: 0 for column in feature_columns
        }

        # Numeric features
        numeric_values = {
            "Release_Year": release_year,
            "Release_Month": release_month,
            "Vote_Count": vote_count,
            "Vote_Average": vote_average
        }

        for column, value in numeric_values.items():
            if column in input_data:
                input_data[column] = value

        # Genre features
        for genre in selected_genres:
            column = f"Genre_{genre}"
            if column in input_data:
                input_data[column] = 1

        # Language feature
        language_column = f"Language_{language}"
        if language_column in input_data:
            input_data[language_column] = 1

        # Keep exactly the same feature order used during training
        input_df = pd.DataFrame(
            [[input_data[col] for col in feature_columns]],
            columns=feature_columns
        )

        prediction = model.predict(input_df)[0]

        st.divider()
        st.header("📊 Prediction Result")

        st.metric(
            label="Predicted Movie Popularity",
            value=f"{prediction:.2f}"
        )

        st.success("Movie popularity prediction completed successfully!")

        st.caption(
            "This prediction is an estimate based on the trained Random Forest model."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")

# ---------------- FOOTER ----------------
st.divider()

st.markdown(
    "<center>Made with ❤️ using Python, Machine Learning & Streamlit</center>",
    unsafe_allow_html=True
)
