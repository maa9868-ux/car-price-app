import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

from utils.data import load_data
from utils.models import train_models

st.title("🔍 Explainability (SHAP)")
st.markdown("---")

df = load_data()
results, _ = train_models()

model_name = "XGBoost" if "XGBoost" in results else "Random Forest"
pipe = results[model_name]["model"]
prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]


@st.cache_resource
def compute_shap(_prep, _model, model_name):
    X = df[_prep.feature_names_in_]
    X_enc = _prep.transform(X)
    if hasattr(X_enc, "toarray"):
        X_enc = X_enc.toarray()
    names = [n.split("__")[-1] for n in _prep.get_feature_names_out()]
    X_enc = pd.DataFrame(X_enc, columns=names, index=X.index)
    try:
        shap_values = shap.TreeExplainer(_model)(X_enc)
    except Exception:
        shap_values = shap.Explainer(_model.predict, X_enc)(X_enc)
    return X_enc, shap_values


X_enc, shap_values = compute_shap(prep, model, model_name)
mean_shap = pd.Series(abs(shap_values.values).mean(axis=0), index=X_enc.columns).sort_values(ascending=False)
a, b, c = mean_shap.index[:3]

st.subheader("🎯 Feature importance")
st.write(f"Average impact of each feature on the price predicted by the {model_name} model.")
top = mean_shap.head(15).sort_values()
fig = px.bar(x=top.values, y=top.index, orientation="h")
fig.update_layout(xaxis_title="Mean |SHAP value| ($)", yaxis_title="", height=500)
st.plotly_chart(fig, width="stretch")
st.success(
    f"The top drivers are {a} (±${mean_shap[a]:,.0f} on average), {b} (±${mean_shap[b]:,.0f}) "
    f"and {c} (±${mean_shap[c]:,.0f})."
)

st.subheader(" ")
st.subheader("🎯 Driving variables")
tab1, tab2, tab3 = st.tabs(["Summary", "By feature", "By car"])

with tab1:
    st.write("Each dot is a car. Red = high feature value, blue = low. Dots on the right increase the price.")
    plt.figure()
    shap.plots.beeswarm(shap_values, max_display=12, show=False)
    st.pyplot(plt.gcf())
    plt.close()

with tab2:
    feat = st.selectbox("Select a feature:", mean_shap.index[:15].tolist())
    plot_df = pd.DataFrame({
        feat: X_enc[feat],
        "SHAP value ($)": shap_values[:, feat].values,
        "brand": df.loc[X_enc.index, "brand"],
        "price": df.loc[X_enc.index, "price"],
    })
    fig = px.scatter(plot_df, x=feat, y="SHAP value ($)", color="price", hover_data=["brand"])
    fig.add_hline(y=0, line_dash="dash", line_color="grey")
    st.plotly_chart(fig, width="stretch")
    st.write(f"Effect of {feat} on the predicted price: above 0 increases it, below 0 decreases it.")

with tab3:
    labels = {i: f"{str(df.loc[i, 'brand']).title()} {df.loc[i, 'carbody']} (${df.loc[i, 'price']:,.0f})"
              for i in X_enc.index}
    car = st.selectbox("Select a car:", list(labels), format_func=lambda i: labels[i])
    pos = X_enc.index.get_loc(car)
    predicted = pipe.predict(df.loc[[car], prep.feature_names_in_])[0]

    c1, c2 = st.columns(2)
    c1.metric("Real price", f"${df.loc[car, 'price']:,.0f}")
    c2.metric("Predicted price", f"${predicted:,.0f}")
    plt.figure()
    shap.plots.waterfall(shap_values[pos], max_display=10, show=False)
    st.pyplot(plt.gcf())
    plt.close()

    contrib = pd.Series(shap_values.values[pos], index=X_enc.columns)
    st.success(
        f"For this car, {contrib.idxmax()} adds the most to the price (+${contrib.max():,.0f}) "
        f"and {contrib.idxmin()} reduces it the most (-${abs(contrib.min()):,.0f})."
    )
