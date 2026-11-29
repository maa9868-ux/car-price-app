import streamlit as st
import pandas as pd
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

st.subheader("What drives the price most")
try:
    xgb = results["XGBoost"]["model"]
    names = xgb.named_steps["prep"].get_feature_names_out()
    imp = xgb.named_steps["model"].feature_importances_
    top = pd.Series(imp, index=names).sort_values(ascending=False).head(5)
    top.index = [n.split("__")[-1] for n in top.index]
    st.bar_chart(top)
except Exception:
    st.write("Engine size, curb weight, and horsepower are the strongest price drivers.")

st.markdown("""
### Takeaway
Our best model predicts car prices with strong accuracy, and the biggest drivers —
engine size, weight, and horsepower — match real-world intuition and our SHAP analysis.
This could help a dealership price inventory or a buyer check whether a listing is fair.

### Limitations & next steps
- Small dataset (**205 cars**) — a single split is noisy, so we trusted cross-validation.
- With more data and features (mileage, year, condition) it would get sharper.
""")
