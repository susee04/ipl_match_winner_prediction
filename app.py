import streamlit as st
import pandas as pd
import pickle


model = pickle.load(open("notebooks/ipl_model.pkl", "rb"))
label_encoders = pickle.load(open("notebooks/label_encoders.pkl", "rb"))
winner_encoder = pickle.load(open("notebooks/winner_encoder.pkl", "rb"))

st.title("🏏 IPL Match Winner Prediction")


bat_first = st.selectbox(
    "Bat First",
    label_encoders['Bat First'].classes_
)

bat_second = st.selectbox(
    "Bat Second",
    label_encoders['Bat Second'].classes_
)

venue = st.selectbox(
    "Venue",
    label_encoders['Venue'].classes_
)

city = st.selectbox(
    "City",
    label_encoders['city'].classes_
)

toss_winner = st.selectbox(
    "Toss Winner",
    label_encoders['toss_winner'].classes_
)

toss_decision = st.selectbox(
    "Toss Decision",
    label_encoders['toss_decision'].classes_
)

season = st.selectbox(
    "Season",
    label_encoders['season'].classes_
)

if st.button("Predict Winner"):

    sample_match = pd.DataFrame({
        'Bat First': [bat_first],
        'Bat Second': [bat_second],
        'Venue': [venue],
        'city': [city],
        'toss_winner': [toss_winner],
        'toss_decision': [toss_decision],
        'season': [season]
    })

    
    for column in sample_match.columns:
        sample_match[column] = label_encoders[column].transform(
            sample_match[column].astype(str)
        )

    
    prediction = model.predict(sample_match)

    predicted_winner = winner_encoder.inverse_transform(prediction)

    st.success(f"🏆 Predicted Winner: {predicted_winner[0]}")