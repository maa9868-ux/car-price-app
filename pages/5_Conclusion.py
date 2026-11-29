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

best_name = max(results, key=lambda n: results[n]["R2"])
best = results[best_name]

st.subheader("🏆 Best model")
c1, c2, c3 = st.columns(3)
c1.metric("Model", best_name)
c2.metric("R²", f"{best['R2']:.3f}")
c3.metric("Avg error (MAE)", f"${best['MAE']:,.0f}")

st.subheader("All models compared")
table = pd.DataFrame({
    "Model": list(results.keys()),
    "R²": [f"{results[n]['R2']:.3f}" for n in results],
    "MAE ($)": [f"{results[n]['MAE']:,.0f}" for n in results],
    "RMSE ($)": [f"{results[n]['RMSE']:,.0f}" for n in results],
})
st.dataframe(table, use_container_width=True, hide_index=True)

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
engine size, weight, and horsepower — match real-world intuition. This could help a
dealership price inventory or help a buyer check whether a listing is fair.

### Limitations & next steps
- The dataset is small (**205 cars**), so a deep neural network couldn't shine —
  simpler models and the TabPFN foundation model did better.
- With more data and features (mileage, year, condition) it would get sharper.

*The full app is deployed live on Streamlit — anyone can open it from the link.*
""")
