import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from utils.data import load_data

WANDB_PROJECT = "car-price-tuning"
RANDOM_STATE = 42

st.title("⚙️ Hyperparameter Tuning (W&B)")
st.markdown(
    "**Parameters** are learned by the model from the data (e.g. where a tree splits). "
    "**Hyperparameters** are the knobs *we* choose before training (e.g. `max_depth`, `n_estimators`, "
    "`learning_rate`). Tuning = searching for the best knobs. Every experiment is tracked in **Weights & Biases**."
)


def make_pipe(model, text_cols, num_cols):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), text_cols),
        ("num", StandardScaler(), num_cols),
    ])
    return Pipeline([("prep", prep), ("model", model)])


@st.cache_data(show_spinner=False)
def run_tuning():
    df = load_data()
    X = df.drop(columns=[c for c in ["price", "car_ID", "CarName"] if c in df.columns])
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    text_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"rmse": "neg_root_mean_squared_error", "r2": "r2"}

    baseline_models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(random_state=RANDOM_STATE),
        "KNN": KNeighborsRegressor(),
    }
    rows = []
    for name, model in baseline_models.items():
        s = cross_validate(make_pipe(model, text_cols, num_cols), X_train, y_train, cv=cv, scoring=scoring)
        rows.append({"model": name, "cv_rmse": -s["test_rmse"].mean(),
                     "cv_rmse_std": s["test_rmse"].std(), "cv_r2": s["test_r2"].mean()})
    baseline = pd.DataFrame(rows).sort_values("cv_rmse")

    rows = []
    for depth in range(1, 16):
        tree = DecisionTreeRegressor(max_depth=depth, random_state=RANDOM_STATE)
        s = cross_validate(make_pipe(tree, text_cols, num_cols), X_train, y_train, cv=cv,
                           scoring=scoring, return_train_score=True)
        rows.append({"max_depth": depth, "train_rmse": -s["train_rmse"].mean(), "cv_rmse": -s["test_rmse"].mean()})
    depth_curve = pd.DataFrame(rows)

    param_grid = {
        "model__n_estimators": [100, 300],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    }
    grid = GridSearchCV(make_pipe(RandomForestRegressor(random_state=RANDOM_STATE), text_cols, num_cols),
                        param_grid, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1)
    grid.fit(X_train, y_train)
    grid_results = pd.DataFrame(grid.cv_results_["params"])
    grid_results.columns = [c.replace("model__", "") for c in grid_results.columns]
    grid_results["max_depth"] = grid_results["max_depth"].fillna(0).astype(int)
    grid_results["cv_rmse"] = -grid.cv_results_["mean_test_score"]
    grid_results = grid_results.sort_values("cv_rmse")

    param_dist = {
        "model__n_estimators": [100, 200, 300, 500, 800],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": loguniform(0.005, 0.3),
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
    }
    rand = RandomizedSearchCV(make_pipe(XGBRegressor(random_state=RANDOM_STATE), text_cols, num_cols),
                              param_dist, n_iter=30, scoring="neg_root_mean_squared_error", cv=cv,
                              random_state=RANDOM_STATE, n_jobs=-1)
    rand.fit(X_train, y_train)
    random_results = pd.DataFrame(rand.cv_results_["params"])
    random_results.columns = [c.replace("model__", "") for c in random_results.columns]
    random_results["cv_rmse"] = -rand.cv_results_["mean_test_score"]
    random_results["trial"] = range(1, len(random_results) + 1)

    candidates = {
        "Random Forest (tuned)": (grid.best_estimator_, grid.best_params_, -grid.best_score_),
        "XGBoost (tuned)": (rand.best_estimator_, rand.best_params_, -rand.best_score_),
    }
    best_name = min(candidates, key=lambda n: candidates[n][2])
    best_model, best_params, best_cv_rmse = candidates[best_name]
    pred = best_model.predict(X_test)

    summary = {
        "best_model": best_name,
        "best_params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in best_params.items()},
        "best_cv_rmse": float(best_cv_rmse),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "test_r2": float(r2_score(y_test, pred)),
        "baseline_best_model": baseline.iloc[0]["model"],
        "baseline_best_cv_rmse": float(baseline.iloc[0]["cv_rmse"]),
        "grid_fits": len(grid_results) * 5,
        "random_fits": len(random_results) * 5,
        "grid_best_cv_rmse": float(-grid.best_score_),
        "random_best_cv_rmse": float(-rand.best_score_),
    }
    return baseline, depth_curve, grid_results, random_results, summary


with st.spinner("Running ~100 experiments with 5-fold cross-validation (about a minute, only the first time)..."):
    baseline, depth_curve, grid_results, random_results, summary = run_tuning()

improvement = (summary["baseline_best_cv_rmse"] - summary["best_cv_rmse"]) / summary["baseline_best_cv_rmse"] * 100


def log_to_wandb():
    import wandb

    wandb.login(key=st.secrets["WANDB_API_KEY"])
    experiments = {
        "1-baseline": baseline, "2-max_depth-loop": depth_curve,
        "3-grid-search-random-forest": grid_results, "4-random-search-xgboost": random_results,
    }
    for name, table in experiments.items():
        run = wandb.init(project=WANDB_PROJECT, name=name, config={"cv_folds": 5})
        for _, row in table.iterrows():
            run.log({k: float(v) for k, v in row.items() if isinstance(v, (int, float, np.number))})
        run.log({"all_trials": wandb.Table(dataframe=table)})
        run.summary["best_cv_rmse"] = float(table["cv_rmse"].min())
        project_url = run.url.split("/runs/")[0]
        run.finish()
    run = wandb.init(project=WANDB_PROJECT, name="5-selected-best-model",
                     config={"model": summary["best_model"], **summary["best_params"]})
    run.log({"best_cv_rmse": summary["best_cv_rmse"], "test_rmse": summary["test_rmse"], "test_r2": summary["test_r2"]})
    run.finish()
    return project_url


try:
    has_key = "WANDB_API_KEY" in st.secrets
except Exception:
    has_key = False

st.header("🏆 Result at a glance")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Selected best model", summary["best_model"])
k2.metric("Error before tuning", f"${summary['baseline_best_cv_rmse']:,.0f}", summary["baseline_best_model"], delta_color="off")
k3.metric("Error after tuning", f"${summary['best_cv_rmse']:,.0f}", f"{-improvement:.1f}%", delta_color="inverse")
k4.metric("R² on unseen test cars", f"{summary['test_r2']:.3f}")
st.caption("Error = RMSE with 5-fold cross-validation: on average, how many dollars a prediction is off. Lower is better.")

if has_key:
    if st.button("📤 Log all experiments to Weights & Biases"):
        with st.spinner("Sending the experiments to W&B..."):
            st.session_state["wandb_url"] = log_to_wandb()
    if "wandb_url" in st.session_state:
        st.link_button("📊 Open our W&B dashboard", st.session_state["wandb_url"])
else:
    st.caption("W&B logging is off: add `WANDB_API_KEY` in the app's Secrets on Streamlit Cloud to turn it on.")

with st.expander("📏 How we measured honestly: 5-fold cross-validation"):
    st.markdown(
        """
One train/test split can be lucky or unlucky, so we split the training cars into **5 folds**:
train on 4, validate on the 5th, rotate 5 times and **average the 5 scores**.
Every score on this page is a cross-validated score. The test set (20% of cars) is used **only once**, at the very end.
"""
    )

tab1, tab2, tab3, tab4 = st.tabs(["1️⃣ Baseline", "2️⃣ max_depth loop", "3️⃣ Grid search", "4️⃣ Random search"])

with tab1:
    fig = px.bar(
        baseline.sort_values("cv_rmse", ascending=False), x="cv_rmse", y="model", orientation="h",
        error_x="cv_rmse_std", text_auto=",.0f", title="Every model with default settings (our floor)",
    )
    fig.update_layout(xaxis_title="CV RMSE ($), lower = better", yaxis_title="")
    st.plotly_chart(fig, width="stretch")
    st.info(
        f"**Insight:** with default settings, **{summary['baseline_best_model']}** is the best at "
        f"**${summary['baseline_best_cv_rmse']:,.0f}** average error. This is the number every tuned "
        "model must beat, otherwise tuning isn't worth the compute."
    )

with tab2:
    best_depth = int(depth_curve.loc[depth_curve["cv_rmse"].idxmin(), "max_depth"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=depth_curve["max_depth"], y=depth_curve["train_rmse"], mode="lines+markers", name="Training error"))
    fig.add_trace(go.Scatter(x=depth_curve["max_depth"], y=depth_curve["cv_rmse"], mode="lines+markers", name="Validation error (CV)"))
    fig.add_vline(x=best_depth, line_dash="dash", line_color="green", annotation_text=f"best max_depth = {best_depth}")
    fig.add_vrect(x0=1, x1=best_depth, fillcolor="blue", opacity=0.06, annotation_text="underfit", annotation_position="top left")
    fig.add_vrect(x0=best_depth, x1=15, fillcolor="red", opacity=0.06, annotation_text="overfit", annotation_position="top right")
    fig.update_layout(title="Decision Tree: a for loop on max_depth", xaxis_title="max_depth (how deep the tree is)",
                      yaxis_title="RMSE ($)")
    st.plotly_chart(fig, width="stretch")
    st.info(
        "**Insight:** a **too small** tree underfits (both errors high). A **too big** tree overfits: the "
        "training error drops to almost $0 because it memorises the cars, but the validation error stops "
        f"improving. The sweet spot is **max_depth = {best_depth}**."
    )

with tab3:
    st.markdown(
        f"**GridSearchCV** tries **every** combination: 2 × 3 × 3 = **{len(grid_results)} combinations × 5 folds "
        f"= {summary['grid_fits']} model fits** on a Random Forest."
    )
    best_leaf = int(grid_results.iloc[0]["min_samples_leaf"])
    heat = grid_results[grid_results["min_samples_leaf"] == best_leaf].copy()
    heat["max_depth"] = heat["max_depth"].astype(str).replace("0", "None")
    heat = heat.pivot(index="max_depth", columns="n_estimators", values="cv_rmse")
    fig = px.imshow(heat.round(0), text_auto=",.0f", color_continuous_scale="RdYlGn_r", aspect="auto",
                    title=f"CV RMSE ($) for each combination (min_samples_leaf = {best_leaf})")
    fig.update_layout(xaxis_title="n_estimators (number of trees)", yaxis_title="max_depth")
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Top 5 combinations**")
    st.dataframe(grid_results.head(5).style.format({"cv_rmse": "${:,.0f}"}), width="stretch", hide_index=True)
    st.info(
        f"**Insight:** best Random Forest error = **${summary['grid_best_cv_rmse']:,.0f}**. Grid search is easy to "
        "explain, but the cost multiplies with every knob you add, so for XGBoost (5 knobs) we used random search."
    )

with tab4:
    st.markdown(
        f"**RandomizedSearchCV** tried **{len(random_results)} random XGBoost settings** "
        f"({summary['random_fits']} fits). Same budget as a small grid, but it tests many more distinct values."
    )
    random_results["best so far"] = random_results["cv_rmse"].cummin()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=random_results["trial"], y=random_results["cv_rmse"], mode="markers", name="Each trial"))
    fig.add_trace(go.Scatter(x=random_results["trial"], y=random_results["best so far"], mode="lines",
                             name="Best so far", line_shape="hv"))
    fig.update_layout(title="Search history: is it still improving?", xaxis_title="Trial", yaxis_title="CV RMSE ($)")
    st.plotly_chart(fig, width="stretch")

    dims = ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "cv_rmse"]
    fig = px.parallel_coordinates(random_results[dims], color="cv_rmse", color_continuous_scale="RdYlGn_r",
                                  title="Parallel coordinates: follow the green lines to find the sweet spot")
    st.plotly_chart(fig, width="stretch")
    st.info(
        f"**Insight:** the best XGBoost reached **${summary['random_best_cv_rmse']:,.0f}**. When the "
        "\"best so far\" line goes flat, more trials stop paying off, which tells us when to stop tuning."
    )

st.divider()
compare = pd.DataFrame({
    "Method": ["Baseline (default settings)", "Grid search (Random Forest)", "Random search (XGBoost)"],
    "Best CV RMSE ($)": [summary["baseline_best_cv_rmse"], summary["grid_best_cv_rmse"], summary["random_best_cv_rmse"]],
})
st.dataframe(compare.style.format({"Best CV RMSE ($)": "${:,.0f}"}), width="stretch", hide_index=True)

params_text = ", ".join(f"`{k}={round(v, 3) if isinstance(v, float) else v}`" for k, v in summary["best_params"].items())
better = "better" if improvement >= 0 else "worse"
st.success(
    f"**Selected best model: {summary['best_model']}** with {params_text}.  \n"
    f"Cross-validated error **${summary['best_cv_rmse']:,.0f}** (vs ${summary['baseline_best_cv_rmse']:,.0f} before "
    f"tuning, {abs(improvement):.1f}% {better}). On test cars it has never seen: **RMSE ${summary['test_rmse']:,.0f}**, "
    f"**R² = {summary['test_r2']:.3f}**, so it explains {summary['test_r2'] * 100:.0f}% of the variation in car prices."
)
