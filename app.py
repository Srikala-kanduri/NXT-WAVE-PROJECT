import streamlit as st
import pandas as pd
import joblib

# Load saved model
model = joblib.load("league_winner_model.pkl")

st.set_page_config(page_title="EPL League Winner Predictor", layout="centered")
st.title("⚽ EPL League Winner Predictor")
st.markdown("Enter team stats and predict whether they are likely to be champions 🏆")

# Input fields
played = st.number_input("Matches Played", min_value=0, max_value=44, value=38)
won = st.number_input("Wins", min_value=0, max_value=44, value=25)
drawn = st.number_input("Draws", min_value=0, max_value=44, value=8)
lost = st.number_input("Losses", min_value=0, max_value=44, value=5)
gf = st.number_input("Goals For (GF)", min_value=0, max_value=150, value=80)
ga = st.number_input("Goals Against (GA)", min_value=0, max_value=150, value=30)
gd = st.number_input("Goal Difference (GD)", min_value=-100, max_value=100, value=50)
points = st.number_input("Points", min_value=0, max_value=114, value=90)

# Prepare input dataframe
input_data = pd.DataFrame({
    "played": [played],
    "won": [won],
    "drawn": [drawn],
    "lost": [lost],
    "gf": [gf],
    "ga": [ga],
    "gd": [gd],
    "points": [points]
})

# Predict button
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0][1] * 100  # probability of being champion
    if prediction == 1:
        st.success(f"🏆 This team is predicted to be the **League Champion!** 🎉 (Chance: {proba:.2f}%)")
    else:
        st.warning(f"⚽ This team is **not likely to win the league.** (Chance: {proba:.2f}%)")
