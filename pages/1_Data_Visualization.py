import streamlit as st
from utils.data import load_data
st.title("📊 Data Visualization")
st.info("Person 2 — build the EDA here: correlation heatmap, price distribution, scatter/box plots, 3–4 insights.")
df = load_data()
