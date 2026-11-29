import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

BRAND_FIX = {"maxda": "mazda", "vokswagen": "volkswagen", "vw": "volkswagen",
             "toyouta": "toyota", "porcshce": "porsche"}

@st.cache_data
def load_data(path="CarPrice_Assignment.csv"):
    df = pd.read_csv(path)
    df["brand"] = df["CarName"].str.split().str[0].str.lower().replace(BRAND_FIX)
    return df.drop(columns=["CarName", "car_ID"])

@st.cache_data
def get_splits(test_size=0.2, random_state=42):
    df = load_data()
    X, y = df.drop(columns=["price"]), df["price"]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def build_preprocessor(X):
    cat = X.select_dtypes(include="object").columns.tolist()
    num = X.select_dtypes(exclude="object").columns.tolist()
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
