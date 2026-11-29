import streamlit as st
from utils.data import load_data

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="wide")
st.title("🚗 Car Price Prediction")
st.subheader("Predicting a car's price from its specifications")
st.markdown("**The problem:** _(Mohammed: write the business case here.)_")

st.header("The dataset")
df = load_data()
st.write(f"{df.shape[0]} rows × {df.shape[1]} columns")
st.dataframe(df.head(20))
