import pandas as pd
import streamlit as st
from utils.data import load_data

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="wide")

df = load_data()
raw = pd.read_csv("CarPrice_Assignment.csv")

# ------------------------------------------------------------------ Header
st.title("🚗 Car Price Prediction")
st.subheader("What should this car cost? Letting the data decide.")

# ------------------------------------------------------------------ Business case
st.header("💼 The business problem")
col1, col2 = st.columns([3, 2])
with col1:
    st.markdown(
        """
Pricing a car is hard. **Price it too high and it sits unsold; price it too low and you
leave money on the table.** Dealerships, online marketplaces and everyday buyers all
need a fast, objective way to estimate a fair price from a car's specifications.

A car manufacturer entering a new market faces the same question: *which features
actually drive price in this market, and how much is each one worth?*

**Our goal:** build a model that predicts a car's **price** from its specs (engine size,
horsepower, body type, brand, fuel type and more) so that:
- 🏷️ **sellers** can price competitively,
- 🛒 **buyers** can tell whether a listing is fair,
- 🏭 **manufacturers** know which features to invest in.

We train several models, compare them, and explain *which features* drive the price.
"""
    )
with col2:
    st.markdown("#### 🧭 How to use this app")
    st.markdown(
        """
1. **Data Visualization**: what the data tells us
2. **Prediction**: 5 models, pick one and predict a price
3. **Explainability**: which features drive the price (SHAP)
4. **Hyperparameter Tuning**: experiments tracked in Weights & Biases
5. **Conclusion**: key takeaways and business value
"""
    )

st.divider()

# ------------------------------------------------------------------ Dataset
st.header("📂 The dataset")
st.markdown(
    "**Car Price dataset** (`CarPrice_Assignment.csv`, from Kaggle). Each row is one car model "
    "with its technical specifications and its list price in US dollars. The **target** we "
    "predict is `price`."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Cars", f"{len(raw)}")
k2.metric("Features", f"{raw.shape[1] - 2}", help="Excluding car_ID and the price target")
k3.metric("Brands", f"{df['brand'].nunique()}")
k4.metric("Median price", f"${df['price'].median():,.0f}")

st.subheader("Preview")
st.dataframe(raw.head(10), width="stretch")

st.subheader("What's in each column")
groups = {
    "🏷️ Identity": "car_ID (row number, dropped), CarName (brand + model, we extract the **brand**), symboling (insurance risk rating, -3 = safe to +3 = risky)",
    "⚙️ Engine & performance": "enginesize, horsepower, peakrpm, cylindernumber, enginetype, fuelsystem, boreratio, stroke, compressionratio",
    "📐 Size & body": "carbody, doornumber, wheelbase, carlength, carwidth, carheight, curbweight (weight in lbs)",
    "⛽ Fuel & drive": "fueltype (gas/diesel), aspiration (std/turbo), drivewheel (fwd/rwd/4wd), enginelocation (front/rear)",
    "📉 Efficiency": "citympg, highwaympg (miles per gallon)",
    "🎯 Target": "**price** (US dollars)",
}
for name, cols in groups.items():
    st.markdown(f"**{name}**: {cols}")

st.subheader("Data quality")
q1, q2, q3 = st.columns(3)
q1.metric("Missing values", int(raw.isna().sum().sum()))
q2.metric("Duplicate rows", int(raw.duplicated().sum()))
q3.metric("Numeric / categorical", f"{raw.select_dtypes('number').shape[1]} / {raw.select_dtypes('object').shape[1]}")
st.markdown(
    """
**Cleaning we did:**
- Extracted the **brand** from `CarName` (e.g. *"alfa-romero giulia"* → *alfa-romero*).
- Fixed brand typos in the raw data: *maxda → mazda, toyouta → toyota, porcshce → porsche, vokswagen / vw → volkswagen*.
- Dropped `car_ID` (just a row number) and `CarName` (replaced by brand).
"""
)

with st.expander("📊 Summary statistics"):
    st.dataframe(df.describe().T.round(2), width="stretch")
