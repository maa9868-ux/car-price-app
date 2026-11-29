import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import shap
import streamlit as st
from sklearn.tree import DecisionTreeRegressor, plot_tree

from utils.data import load_data
from utils.models import train_models

st.title("🔍 Explainability (SHAP)")
st.markdown(
    "A good prediction is not enough: a dealer wants to know **why** a car is worth that price. "
    "Here we open the \"black box\" of our **XGBoost** model to see which variables drive the price."
)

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
        explainer = shap.TreeExplainer(_model)
        shap_values = explainer(X_enc)
    except Exception:
        explainer = shap.Explainer(_model.predict, X_enc)
        shap_values = explainer(X_enc)
    return X_enc, shap_values


X_enc, shap_values = compute_shap(prep, model, model_name)

mean_shap = pd.Series(abs(shap_values.values).mean(axis=0), index=X_enc.columns).sort_values(ascending=False)
top3 = mean_shap.index[:3].tolist()

i1, i2, i3, i4 = st.columns(4)
i1.metric("Model explained", model_name)
for col, feat in zip([i2, i3, i4], top3):
    col.metric(f"Driver: {feat}", f"± ${mean_shap[feat]:,.0f}", "avg impact on price", delta_color="off")

with st.expander("🤔 What is SHAP?"):
    st.markdown(
        """
**SHAP** (SHapley Additive exPlanations) splits every prediction into contributions:

*predicted price = average price + contribution of engine size + contribution of brand + …*

- A **positive** SHAP value pushes the price **up**, a **negative** one pushes it **down**.
- It works car by car (**local**), and averaging over all cars gives the **global** importance.
- Unlike correlation, it shows what the **model** actually uses, after accounting for all other variables.
"""
    )

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1️⃣ Global importance", "2️⃣ Beeswarm", "3️⃣ Dependence", "4️⃣ Explain one car", "🌳 Simple tree"]
)

with tab1:
    top = mean_shap.head(15).sort_values()
    fig = px.bar(
        x=top.values, y=top.index, orientation="h",
        color=top.values, color_continuous_scale="Blues",
        title="Average impact of each variable on the predicted price",
    )
    fig.update_layout(xaxis_title="Mean |SHAP value| ($)", yaxis_title="", coloraxis_showscale=False, height=520)
    st.plotly_chart(fig, width="stretch")
    st.info(
        f"**Insight:** **{top3[0]}**, **{top3[1]}** and **{top3[2]}** move the price the most: on average, "
        f"{top3[0]} alone shifts a car's predicted price by about **${mean_shap.iloc[0]:,.0f}**. "
        "This confirms what we saw in the Data Visualization page, but now measured *inside* the model."
    )

with tab2:
    st.markdown(
        "Each dot is **one car**. **Right** of the line = pushes the price **up**, **left** = pushes it "
        "**down**. **Red** = high value of the variable, **blue** = low value."
    )
    plt.figure()
    shap.plots.beeswarm(shap_values, max_display=12, show=False)
    st.pyplot(plt.gcf())
    plt.close()
    st.info(
        f"**Insight:** for **{top3[0]}**, red dots (high values) sit on the right: the bigger it is, the "
        "more expensive the car. Variables at the bottom barely move the price, so a seller can ignore them."
    )

with tab3:
    feat = st.selectbox("Pick a variable", mean_shap.index[:15].tolist())
    plot_df = pd.DataFrame({
        feat: X_enc[feat],
        "SHAP value ($)": shap_values[:, feat].values,
        "brand": df.loc[X_enc.index, "brand"],
        "price": df.loc[X_enc.index, "price"],
    })
    fig = px.scatter(
        plot_df, x=feat, y="SHAP value ($)", color="price", hover_data=["brand"],
        color_continuous_scale="RdBu_r", title=f"How {feat} changes the predicted price",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="grey")
    st.plotly_chart(fig, width="stretch")
    st.info(
        "**How to read it:** x = the car's value for this variable, y = how many dollars it adds or removes. "
        "A curve that flattens means the effect **saturates**: after a point, more of it doesn't add value."
    )

with tab4:
    labels = {i: f"{str(df.loc[i, 'brand']).title()} {df.loc[i, 'carbody']} - real price ${df.loc[i, 'price']:,.0f}"
              for i in X_enc.index}
    car = st.selectbox("Pick a car", list(labels), format_func=lambda i: labels[i])
    pos = X_enc.index.get_loc(car)

    predicted = pipe.predict(df.loc[[car], prep.feature_names_in_])[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Real price", f"${df.loc[car, 'price']:,.0f}")
    c2.metric("Predicted price", f"${predicted:,.0f}")
    c3.metric("Average car (starting point)", f"${float(shap_values.base_values[pos]):,.0f}")

    plt.figure()
    shap.plots.waterfall(shap_values[pos], max_display=10, show=False)
    st.pyplot(plt.gcf())
    plt.close()
    st.info(
        "**How to read it:** start from the average car price at the bottom. Each bar adds (red) or "
        "removes (blue) dollars until we reach this car's predicted price at the top. This is the "
        "explanation a dealer could show a customer."
    )

with tab5:
    st.markdown(
        "A small **Decision Tree** (max_depth = 3) gives the same story in a form anyone can read: "
        "the **top split is the most important variable**, and each leaf is the average price of its group."
    )
    small_tree = DecisionTreeRegressor(max_depth=3, random_state=42)
    small_tree.fit(X_enc, df.loc[X_enc.index, "price"])
    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(small_tree, feature_names=list(X_enc.columns), filled=True, rounded=True,
              impurity=False, precision=0, fontsize=9, ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    st.info(f"**Insight:** the first question the tree asks is about "
            f"**{X_enc.columns[small_tree.tree_.feature[0]]}**, the single most useful split to separate "
            "cheap and expensive cars.")

st.divider()
st.success(
    f"**What this means for the business:** price is mostly decided by a handful of specs, led by "
    f"**{top3[0]}**, **{top3[1]}** and **{top3[2]}**. A seller can price a car by checking these first, a buyer "
    "can spot an overpriced listing, and a manufacturer knows which features customers actually pay for. "
    "Next, the Hyperparameter Tuning page shows how we made the model as accurate as possible."
)
