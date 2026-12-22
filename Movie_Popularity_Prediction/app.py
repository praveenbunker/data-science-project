
import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Movie Popularity Prediction",
    page_icon="🎬",
    layout="wide"
)

# -----------------------------------
# LOAD MODEL
# -----------------------------------

@st.cache_resource
def load_model():

    if not os.path.exists("movie_model.pkl"):
        st.error("movie_model.pkl file not found!")
        st.stop()

    package = joblib.load("movie_model.pkl")

    model = package["model"]

    # Exact feature names and order used during training
    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Model does not contain original feature names. "
            "Please retrain and save the model with feature names."
        )

    feature_columns = list(model.feature_names_in_)

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError(
            "Duplicate feature names exist in the trained model. "
            "The model needs to be retrained."
        )

    genres = package["genres"]
    languages = package["languages"]

    return model, feature_columns, genres, languages


try:
    model, feature_columns, genres, languages = load_model()
except Exception as e:
    st.error(f"Model Loading Error: {e}")
    st.stop()


# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #10121c;
}

h1 {
    color: #f5c518;
    text-align: center;
}

.stButton button {
    background-color: #f5c518;
    color: black;
    font-weight: bold;
    width: 100%;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# HEADER
# -----------------------------------

st.title("🎬 Movie Popularity Prediction")

st.markdown(
    "<p style='text-align:center;color:#bbbbbb;'>"
    "Predict Movie Popularity Using Machine Learning"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

st.subheader("🎥 Enter Movie Details")


# -----------------------------------
# INPUT FORM
# -----------------------------------

with st.form("movie_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        release_year = st.number_input(
            "Release Year",
            min_value=1900,
            max_value=2100,
            value=2024
        )

        release_month = st.selectbox(
            "Release Month",
            list(range(1, 13))
        )

        vote_count = st.number_input(
            "Vote Count",
            min_value=0,
            value=1000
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
        genres
    )

    submit = st.form_submit_button(
        "🚀 Predict Movie Popularity"
    )


# -----------------------------------
# PREDICTION
# -----------------------------------

if submit:

    try:

        # Create input using EXACT model feature names
        input_data = {
            col: 0 for col in feature_columns
        }

        # Numerical features
        numerical_values = {
            "Release_Year": release_year,
            "Release_Month": release_month,
            "Vote_Count": vote_count,
            "Vote_Average": vote_average
        }

        for col, value in numerical_values.items():

            if col not in input_data:
                raise ValueError(
                    f"Required feature missing from model: {col}"
                )

            input_data[col] = value

        # Genre encoding
        for genre in selected_genres:

            genre_column = "Genre_" + genre.strip()

            if genre_column in input_data:
                input_data[genre_column] = 1

        # Language encoding
        language_column = "Language_" + language

        if language_column in input_data:
            input_data[language_column] = 1

        # Create DataFrame in exact training order
        input_df = pd.DataFrame(
            [[input_data[col] for col in feature_columns]],
            columns=feature_columns
        )

        # Final validation
        if list(input_df.columns) != list(model.feature_names_in_):
            raise ValueError(
                "Input features do not match trained model."
            )

        # Prediction
        prediction = model.predict(input_df)[0]

        # Display result
        st.divider()

        st.subheader("📊 Prediction Result")

        st.metric(
            label="Predicted Movie Popularity",
            value=f"{prediction:.2f}"
        )

        st.success(
            "Movie popularity prediction completed successfully!"
        )

        st.caption(
            "This prediction is an estimate based on the trained "
            "Random Forest model."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.markdown(
    "<center>Made with ❤️ using Python, "
    "Machine Learning & Streamlit</center>",
    unsafe_allow_html=True
)
