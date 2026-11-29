import plotly.express as px
import streamlit as st
from utils.data import load_data

st.title("📊 Data Visualization")
st.markdown("Before building any model, we explore the data to see **what drives a car's price**.")

df = load_data()
num_cols = df.select_dtypes("number").columns.tolist()
cat_cols = df.select_dtypes("object").columns.tolist()
corr = df[num_cols].corr()["price"].drop("price").sort_values()

# ------------------------------------------------------------------ Key insights
st.header("💡 Key insights at a glance")
i1, i2, i3, i4 = st.columns(4)
i1.metric("Strongest driver", "Engine size", f"r = {corr['enginesize']:.2f}")
i2.metric("Most expensive brand", df.groupby("brand")["price"].mean().idxmax().title())
rwd_fwd = df.groupby("drivewheel")["price"].mean()
i3.metric("RWD vs FWD", f"{rwd_fwd['rwd'] / rwd_fwd['fwd']:.1f}× pricier")
i4.metric("Price skew", f"{df['price'].skew():.2f}", "right-skewed", delta_color="off")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1️⃣ Price distribution", "2️⃣ Correlations", "3️⃣ Specs vs price", "4️⃣ Categories", "🔍 Explore yourself"]
)

# ------------------------------------------------------------------ 1. Distribution
with tab1:
    fig = px.histogram(df, x="price", nbins=40, marginal="box", title="How are car prices distributed?")
    fig.update_layout(xaxis_title="Price ($)", yaxis_title="Number of cars")
    st.plotly_chart(fig, width="stretch")
    st.info(
        f"**Insight:** most cars cost under **${df['price'].quantile(0.75):,.0f}** (the median is "
        f"${df['price'].median():,.0f}), but a small group of luxury cars goes up to "
        f"**${df['price'].max():,.0f}**. The prices are **right-skewed**, so a few expensive cars "
        "pull the average up. Errors on those cars will weigh heavily on our models."
    )

# ------------------------------------------------------------------ 2. Correlations
with tab2:
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = px.bar(
            x=corr.values, y=corr.index, orientation="h",
            color=corr.values, color_continuous_scale="RdBu", range_color=[-1, 1],
            title="Correlation of each numeric feature with price",
        )
        fig.update_layout(xaxis_title="Correlation with price", yaxis_title="", coloraxis_showscale=False, height=520)
        st.plotly_chart(fig, width="stretch")
    with c2:
        top = corr.abs().sort_values(ascending=False).head(8).index.tolist() + ["price"]
        fig = px.imshow(
            df[top].corr().round(2), text_auto=True, color_continuous_scale="RdBu", zmin=-1, zmax=1,
            title="Heatmap: top features",
        )
        fig.update_layout(height=520)
        st.plotly_chart(fig, width="stretch")
    st.info(
        f"**Insight:** **engine size ({corr['enginesize']:.2f}), curb weight ({corr['curbweight']:.2f}) "
        f"and horsepower ({corr['horsepower']:.2f})** are strongly linked to price: bigger, more "
        f"powerful cars cost more. **Fuel efficiency (highway mpg {corr['highwaympg']:.2f})** goes the "
        "other way, because economical cars tend to be cheap. Many size features are also correlated "
        "with each other (multicollinearity), which is why we also try models beyond plain linear regression."
    )

# ------------------------------------------------------------------ 3. Scatter
with tab3:
    feat = st.selectbox(
        "Pick a feature", ["enginesize", "curbweight", "horsepower", "carwidth", "highwaympg"],
        format_func=lambda c: c.replace("mpg", " mpg").title(),
    )
    fig = px.scatter(
        df, x=feat, y="price", color="fueltype",
        hover_data=["brand", "carbody"], title=f"Price vs {feat}",
    )
    fig.update_layout(yaxis_title="Price ($)")
    st.plotly_chart(fig, width="stretch")
    st.info(
        "**Insight:** the relationship is close to **linear** for engine size, weight and horsepower, "
        "which is good news for linear regression. The spread widens for expensive cars, where brand "
        "and luxury add a premium the specs alone don't explain."
    )

# ------------------------------------------------------------------ 4. Categories
with tab4:
    c1, c2 = st.columns(2)
    with c1:
        order = df.groupby("brand")["price"].median().sort_values(ascending=False).index
        fig = px.box(df, x="brand", y="price", category_orders={"brand": list(order)}, title="Price by brand")
        fig.update_layout(xaxis_tickangle=-45, yaxis_title="Price ($)")
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = px.box(df, x="drivewheel", y="price", color="drivewheel", title="Price by drive wheel")
        fig.update_layout(showlegend=False, yaxis_title="Price ($)")
        st.plotly_chart(fig, width="stretch")
    c3, c4 = st.columns(2)
    with c3:
        fig = px.box(df, x="carbody", y="price", color="carbody", title="Price by body type")
        fig.update_layout(showlegend=False, yaxis_title="Price ($)")
        st.plotly_chart(fig, width="stretch")
    with c4:
        fig = px.box(df, x="aspiration", y="price", color="fueltype", title="Price by aspiration & fuel")
        fig.update_layout(yaxis_title="Price ($)")
        st.plotly_chart(fig, width="stretch")
    st.info(
        "**Insight:** **brand matters a lot**: Jaguar, Buick and Porsche average over $30k, while "
        "Chevrolet averages about $6k. **Rear-wheel-drive cars cost about twice as much as front-wheel "
        "drive**, since RWD is common in sports and luxury cars. **Turbo** and **diesel** cars are also "
        "pricier on average. Hatchbacks are the cheapest body type."
    )

# ------------------------------------------------------------------ 5. Explore
with tab5:
    st.markdown("Build your own chart.")
    e1, e2, e3 = st.columns(3)
    x = e1.selectbox("X axis", num_cols + cat_cols, index=(num_cols + cat_cols).index("horsepower"))
    y = e2.selectbox("Y axis", num_cols, index=num_cols.index("price"))
    color = e3.selectbox("Color by", ["(none)"] + cat_cols)
    color = None if color == "(none)" else color
    if x in cat_cols:
        fig = px.box(df, x=x, y=y, color=color)
    else:
        fig = px.scatter(df, x=x, y=y, color=color, hover_data=["brand"])
    st.plotly_chart(fig, width="stretch")

st.divider()
st.success(
    "**What this means for modelling:** price is driven mainly by **size and power** "
    "(engine size, weight, horsepower) plus a **brand premium**. These relationships are strong and "
    "fairly linear, so even linear regression should do well, but the luxury outliers and the "
    "correlated features give more flexible models room to improve. Next, the Prediction page tests 5 models."
)
