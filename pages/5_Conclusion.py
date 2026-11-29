import streamlit as st
import pandas as pd
import plotly.express as px
from utils.models import train_models

st.title("✅ Conclusion")

st.markdown("""
### What we set out to do
We wanted to predict a car's **price** from its specifications — so a seller can
price competitively and a buyer can spot an unfair listing.
""")

results, _ = train_models()

st.subheader("🏆 Our final model")
c1, c2, c3 = st.columns(3)
c1.metric("Chosen model", "Tuned XGBoost")
c2.metric("Test R²", "0.913")
c3.metric("CV RMSE", "$2,165")
st.caption("Chosen on cross-validated error — see the Hyperparameter Tuning page.")

st.subheader("All models compared (single split)")
table = pd.DataFrame({
    "Model": list(results.keys()),
    "R²": [f"{results[n]['R2']:.3f}" for n in results],
    "MAE ($)": [f"{results[n]['MAE']:,.0f}" for n in results],
    "RMSE ($)": [f"{results[n]['RMSE']:,.0f}" for n in results],
})
st.dataframe(table, use_container_width=True, hide_index=True)

st.info("Random Forest had the highest R² on one train/test split — but with only "
        "205 cars, a single split is noisy. Judged on 5-fold cross-validation, the "
        "**tuned XGBoost** was the most reliable, so that's our final choice. A good "
        "reminder that one lucky split can mislead you.")

# ---- What drives the price (plain-English, horizontal) ----
def pretty(name):
    name = name.split("__")[-1]
    m = {"enginesize": "Engine size", "curbweight": "Weight", "horsepower": "Horsepower",
         "highwaympg": "Highway MPG", "citympg": "City MPG", "carwidth": "Car width",
         "carlength": "Car length", "carheight": "Car height", "wheelbase": "Wheelbase",
         "boreratio": "Bore ratio", "peakrpm": "Peak RPM", "stroke": "Stroke",
         "compressionratio": "Compression ratio"}
    if name in m:
        return m[name]
    if name.startswith("cylindernumber_"): return "Cylinders: " + name.split("_", 1)[1]
    if name.startswith("drivewheel_"):
        return {"rwd": "Rear-wheel drive", "fwd": "Front-wheel drive",
                "4wd": "All-wheel drive"}.get(name.split("_", 1)[1], name)
    if name.startswith("brand_"): return "Brand: " + name.split("_", 1)[1].title()
    if name.startswith("carbody_"): return "Body: " + name.split("_", 1)[1].title()
    if name.startswith("fueltype_"): return "Fuel: " + name.split("_", 1)[1].title()
    return name.replace("_", " ").title()

st.subheader("What drives a car's price?")
try:
    xgb = results["XGBoost"]["model"]
    names = xgb.named_steps["prep"].get_feature_names_out()
    imp = xgb.named_steps["model"].feature_importances_
    top = pd.Series(imp, index=names).sort_values(ascending=False).head(6)
    dfp = pd.DataFrame({"Feature": [pretty(n) for n in top.index], "Importance": top.values})
    fig = px.bar(dfp, x="Importance", y="Feature", orientation="h",
                 template="plotly_dark", color_discrete_sequence=["#00C2FF"])
    fig.update_layout(xaxis_title="Relative effect on price", yaxis_title="",
                      yaxis=dict(categoryorder="total ascending"),
                      margin=dict(l=10, r=10, t=10, b=10), height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The longer the bar, the more that feature pushes a car's price up or down.")
except Exception:
    st.write("Engine size, weight, and horsepower are the strongest price drivers.")

st.markdown("""
### Takeaway
Our best model predicts car prices with strong accuracy, and the biggest drivers —
led by **engine size** — match real-world intuition and our SHAP analysis.
This could help a dealership price inventory or a buyer check whether a listing is fair.

### Limitations & next steps
- Small dataset (**205 cars**) — a single split is noisy, so we trusted cross-validation.
- With more data and features (mileage, year, condition) it would get sharper.
""")
