import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.models import TABPFN_OK, TABPFN_IMPORT_ERROR, build_models, cv_metrics, train_models

st.title("🤖 Prediction — 5 Models")
st.markdown(
    "Five models predict a car's price from its specifications. Pick one to see how it "
    "performs, then predict the price of your own car."
)

if not TABPFN_OK:
    st.warning("TabPFN is not installed, so it is missing from this comparison. Install it with `pip install tabpfn`.")

results, (X_tr, X_te, y_tr, y_te) = train_models()

# TEMPORARY DEBUG: shows why TabPFN is missing. Delete this block once TabPFN works.
if "TabPFN" not in results:
    st.error("TabPFN is missing from the results. Here is why:")
    if not TABPFN_OK:
        st.code(TABPFN_IMPORT_ERROR)
    else:
        try:
            build_models(X_tr)["TabPFN"].fit(X_tr, y_tr)
        except Exception as e:
            st.exception(e)

# ------------------------------------------------------------------ 1. Model selector
st.subheader("1️⃣ Choose a model")
model_name = st.selectbox("Model", list(results.keys()))
r = results[model_name]
c1, c2, c3 = st.columns(3)
c1.metric("Test R²", f"{r['R2']:.3f}")
c2.metric("Test MAE", f"${r['MAE']:,.0f}")
c3.metric("Test RMSE", f"${r['RMSE']:,.0f}")

# ------------------------------------------------------------------ 2. CV metrics table
st.subheader("2️⃣ Model comparison (5-fold cross-validation)")
st.caption(
    "Each model is trained and tested five times on the training data, with a different fifth "
    "held out each time. The scores below are averaged. The test set is kept aside for the charts."
)
cv = cv_metrics()
st.dataframe(
    cv.style.format({
        "R² (mean)": "{:.3f}",
        "R² (std)": "{:.3f}",
        "MAE $": "${:,.0f}",
        "RMSE $": "${:,.0f}",
    }),
    hide_index=True,
    width="stretch",
)

# ------------------------------------------------------------------ 3. Actual vs predicted
st.subheader("3️⃣ Actual vs predicted")
st.caption("Each dot is a car from the test set. Dots on the dashed line are perfect predictions.")
fig = px.scatter(
    x=y_te.values,
    y=r["pred"],
    hover_name=X_te["brand"].str.title().values,
    labels={"x": "Actual price ($)", "y": "Predicted price ($)"},
    title=f"{model_name}: actual vs predicted (test set)",
)
lo = float(min(y_te.min(), r["pred"].min()))
hi = float(max(y_te.max(), r["pred"].max()))
fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                         line=dict(dash="dash", color="grey"), name="Perfect prediction"))
st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ 4. Predict your own car
st.subheader("4️⃣ Predict your own car")
st.caption("Set the main specs. Everything else is filled in with a typical value from the training data.")

num_cols = X_tr.select_dtypes(exclude="object").columns.tolist()
cat_cols = X_tr.select_dtypes(include="object").columns.tolist()
defaults = {c: X_tr[c].median() for c in num_cols}
defaults.update({c: X_tr[c].mode()[0] for c in cat_cols})

CATEGORICAL = ["brand", "fueltype", "carbody", "drivewheel", "enginetype"]
NUMERIC = ["enginesize", "horsepower", "curbweight", "citympg", "highwaympg", "wheelbase"]

with st.form("predict_own_car"):
    left, right = st.columns(2)
    inputs = {}
    with left:
        for c in CATEGORICAL:
            opts = sorted(X_tr[c].unique().tolist())
            inputs[c] = st.selectbox(
                c.title(), opts, index=opts.index(defaults[c]),
                format_func=lambda v: str(v).title(),
            )
    with right:
        for c in NUMERIC:
            lo_v, hi_v = float(X_tr[c].min()), float(X_tr[c].max())
            inputs[c] = st.slider(c, lo_v, hi_v, float(defaults[c]))
    submitted = st.form_submit_button("Predict price")

if submitted:
    # Column order must match training exactly
    row = pd.DataFrame([{**defaults, **inputs}])[X_tr.columns]
    preds = {name: float(res["model"].predict(row)[0]) for name, res in results.items()}
    st.success(f"Estimated price with {model_name}: **${preds[model_name]:,.0f}**")
    st.markdown("**All models for the same car:**")
    st.dataframe(
        pd.DataFrame({"Model": list(preds), "Predicted price": [f"${v:,.0f}" for v in preds.values()]}),
        hide_index=True,
        width="stretch",
    )
    st.caption("These are estimates from a 205-car dataset, not a valuation.")
