"""Run after train.py: streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st

df = pd.read_csv("data/student-por.csv", sep=";").drop(columns=["G1", "G2", "G3"])
model = joblib.load("models/model.joblib")
st.title("Student At-Risk Predictor")
st.caption("Demo trained on Portuguese school data. Not for real decisions about students.")
row = {}
for c in df.columns:
    if df[c].dtype.kind in "iu":
        row[c] = st.number_input(c, int(df[c].min()), int(df[c].max()), int(df[c].median()))
    else:
        row[c] = st.selectbox(c, sorted(df[c].unique()))
if st.button("Predict"):
    p = model.predict_proba(pd.DataFrame([row]))[0, 1]
    (st.error if p >= 0.5 else st.success)(f"{'At risk of failing' if p >= 0.5 else 'Likely to pass'} (risk score {p:.0%})")
