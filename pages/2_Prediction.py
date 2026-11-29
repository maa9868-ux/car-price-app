import streamlit as st
from utils.models import train_models
st.title("🤖 Prediction — 5 Models")
st.info("Person 3 — add DNN + TabPFN in utils/models.py, then build: model selector, metrics table (5-fold CV), actual-vs-predicted, 'predict your own car' form.")
results, _ = train_models()
