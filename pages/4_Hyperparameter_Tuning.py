import numpy as np
import pandas as pd
import plotly.express as px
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
st.markdown("---")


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

    baseline_models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(random_state=RANDOM_STATE),
        "KNN": KNeighborsRegressor(),
    }
    rows = []
    for name, model in baseline_models.items():
        s = cross_validate(make_pipe(model, text_cols, num_cols), X_train, y_train, cv=cv,
                           scoring="neg_root_mean_squared_error")
        rows.append({"model": name, "cv_rmse": -s["test_score"].mean()})
    baseline = pd.DataFrame(rows).sort_values("cv_rmse")

    grid = GridSearchCV(
        make_pipe(RandomForestRegressor(random_state=RANDOM_STATE), text_cols, num_cols),
        {
            "model__n_estimators": [100, 300],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        },
        scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    grid_results = pd.DataFrame(grid.cv_results_["params"])
    grid_results.columns = [c.replace("model__", "") for c in grid_results.columns]
    grid_results["max_depth"] = grid_results["max_depth"].fillna(0).astype(int)
    grid_results["cv_rmse"] = -grid.cv_results_["mean_test_score"]
    grid_results = grid_results.sort_values("cv_rmse")

    rand = RandomizedSearchCV(
        make_pipe(XGBRegressor(random_state=RANDOM_STATE), text_cols, num_cols),
        {
            "model__n_estimators": [100, 200, 300, 500, 800],
            "model__max_depth": [2, 3, 4, 5, 6],
            "model__learning_rate": loguniform(0.005, 0.3),
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
        },
        n_iter=30, scoring="neg_root_mean_squared_error", cv=cv, random_state=RANDOM_STATE, n_jobs=-1,
    )
    rand.fit(X_train, y_train)
    random_results = pd.DataFrame(rand.cv_results_["params"])
    random_results.columns = [c.replace("model__", "") for c in random_results.columns]
    random_results["cv_rmse"] = -rand.cv_results_["mean_test_score"]
    random_results = random_results.sort_values("cv_rmse")

    def clean(params):
        return {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in params.items()}

    candidates = {
        "Random Forest": (grid.best_estimator_, clean(grid.best_params_), -grid.best_score_),
        "XGBoost": (rand.best_estimator_, clean(rand.best_params_), -rand.best_score_),
    }
    best_name = min(candidates, key=lambda n: candidates[n][2])
    best_model, best_params, best_cv_rmse = candidates[best_name]
    pred = best_model.predict(X_test)

    summary = {
        "best_model": best_name,
        "best_params": best_params,
        "best_cv_rmse": float(best_cv_rmse),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "test_r2": float(r2_score(y_test, pred)),
        "rf_params": candidates["Random Forest"][1],
        "rf_cv_rmse": float(-grid.best_score_),
        "xgb_params": candidates["XGBoost"][1],
        "xgb_cv_rmse": float(-rand.best_score_),
    }
    return baseline, grid_results, random_results, summary


with st.spinner("Running the tuning experiments..."):
    baseline, grid_results, random_results, summary = run_tuning()
untuned = baseline.set_index("model")["cv_rmse"]


def log_to_wandb():
    import wandb

    wandb.login(key=st.secrets["WANDB_API_KEY"])
    for name, table in {"baseline": baseline, "rf-grid-search": grid_results,
                        "xgb-random-search": random_results}.items():
        run = wandb.init(project=WANDB_PROJECT, name=name)
        for _, row in table.iterrows():
            run.log({k: float(v) for k, v in row.items() if isinstance(v, (int, float, np.number))})
        run.log({"trials": wandb.Table(dataframe=table)})
        run.summary["best_cv_rmse"] = float(table["cv_rmse"].min())
        url = run.url.split("/runs/")[0]
        run.finish()
    run = wandb.init(project=WANDB_PROJECT, name="best-model",
                     config={"model": summary["best_model"], **summary["best_params"]})
    run.log({"cv_rmse": summary["best_cv_rmse"], "test_rmse": summary["test_rmse"], "test_r2": summary["test_r2"]})
    run.finish()
    return url


st.subheader("🎯 Baseline")
st.write("Cross-validated error (5 folds) of each model with default settings.")
fig = px.bar(baseline.sort_values("cv_rmse", ascending=False), x="cv_rmse", y="model",
             orientation="h", text_auto=",.0f")
fig.update_layout(xaxis_title="CV RMSE ($)", yaxis_title="")
st.plotly_chart(fig, width="stretch")
st.success(f"Before tuning, {baseline.iloc[0]['model']} has the lowest error (${baseline.iloc[0]['cv_rmse']:,.0f}).")

st.subheader(" ")
st.subheader("🎯 Tuning")
tab1, tab2 = st.tabs(["Random Forest", "XGBoost"])

with tab1:
    with st.expander("Tuning params code"):
        st.code('''
param_grid = {
    "n_estimators": [100, 300],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}
grid = GridSearchCV(rf, param_grid, scoring="neg_root_mean_squared_error", cv=5)
grid.fit(X_train, y_train)
''')
    best_leaf = int(grid_results.iloc[0]["min_samples_leaf"])
    heat = grid_results[grid_results["min_samples_leaf"] == best_leaf].copy()
    heat["max_depth"] = heat["max_depth"].astype(str).replace("0", "None")
    heat = heat.pivot(index="max_depth", columns="n_estimators", values="cv_rmse")
    fig = px.imshow(heat.round(0), text_auto=",.0f", color_continuous_scale="RdYlGn_r", aspect="auto",
                    title=f"CV RMSE ($), min_samples_leaf = {best_leaf}")
    st.plotly_chart(fig, width="stretch")
    st.write("Best params: ")
    st.json(summary["rf_params"])
    st.success(f"Tuned Random Forest: ${summary['rf_cv_rmse']:,.0f} vs ${untuned['Random Forest']:,.0f} with default settings.")

with tab2:
    with st.expander("Tuning params code"):
        st.code('''
param_dist = {
    "n_estimators": [100, 200, 300, 500, 800],
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": loguniform(0.005, 0.3),
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
}
search = RandomizedSearchCV(xgb, param_dist, n_iter=30, scoring="neg_root_mean_squared_error", cv=5)
search.fit(X_train, y_train)
''')
    fig = px.scatter(random_results, x="learning_rate", y="cv_rmse", color="max_depth",
                     size="n_estimators", log_x=True, title="CV RMSE ($) of each trial")
    st.plotly_chart(fig, width="stretch")
    st.write("Best params: ")
    st.json({k: round(v, 4) if isinstance(v, float) else v for k, v in summary["xgb_params"].items()})
    st.success(f"Tuned XGBoost: ${summary['xgb_cv_rmse']:,.0f} vs ${untuned['XGBoost']:,.0f} with default settings.")

st.subheader(" ")
st.subheader("🎯 Experiment tracking")
try:
    has_key = "WANDB_API_KEY" in st.secrets
except Exception:
    has_key = False
if has_key:
    if st.button("Log experiments to Weights & Biases"):
        with st.spinner("Logging to W&B..."):
            st.session_state["wandb_url"] = log_to_wandb()
    if "wandb_url" in st.session_state:
        st.link_button("Open W&B dashboard", st.session_state["wandb_url"])
else:
    st.write("Add `WANDB_API_KEY` to the app secrets to log the experiments to Weights & Biases.")

st.subheader(" ")
st.subheader("🎯 Best model")
c1, c2, c3 = st.columns(3)
c1.metric("Model", f"Tuned {summary['best_model']}")
c2.metric("Test R²", f"{summary['test_r2']:.3f}")
c3.metric("Test RMSE", f"${summary['test_rmse']:,.0f}")
st.success(
    f"The tuned {summary['best_model']} has the lowest cross-validated error "
    f"(${summary['best_cv_rmse']:,.0f}) and is selected as the best model."
)
