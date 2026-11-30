import numpy as np
import pandas as pd
import streamlit as st
import os
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from utils.data import build_preprocessor, get_splits

# TabPFN via the hosted cloud API (no local PyTorch needed).
TABPFN_IMPORT_ERROR = None
try:
    from tabpfn_client import TabPFNRegressor, set_access_token
    _token = None
    try:
        _token = st.secrets["TABPFN_TOKEN"]
    except Exception:
        _token = os.environ.get("TABPFN_TOKEN")
    if _token:
        set_access_token(_token)
        TABPFN_OK = True
    else:
        TABPFN_OK = False
        TABPFN_IMPORT_ERROR = "No TABPFN_TOKEN found in Streamlit secrets."
except Exception as e:
    TABPFN_OK = False
    TABPFN_IMPORT_ERROR = f"{type(e).__name__}: {e}"

RANDOM_STATE = 42
N_FOLDS = 5


class ToDense(TransformerMixin, BaseEstimator):
    """Turn sparse one-hot output into a dense array."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def make_dnn():
    """Feed-forward neural network (multi-layer perceptron), lightweight (no TensorFlow)."""
    net = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        learning_rate_init=1e-3,
        max_iter=1000,
        early_stopping=True,
        n_iter_no_change=30,
        random_state=RANDOM_STATE,
    )
    return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())


def _pipe(model, X, dense=False):
    steps = [("prep", build_preprocessor(X))]
    if dense:
        steps.append(("dense", ToDense()))
    steps.append(("model", model))
    return Pipeline(steps)


def build_models(X):
    models = {
        "Linear Regression": _pipe(LinearRegression(), X),
        "Random Forest": _pipe(RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE), X),
        "XGBoost": _pipe(
            XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE), X
        ),
        "DNN": _pipe(make_dnn(), X, dense=True),
    }
    if TABPFN_OK:
        models["TabPFN"] = _pipe(TabPFNRegressor(), X, dense=True)
    return models


@st.cache_resource
def train_models():
    X_tr, X_te, y_tr, y_te = get_splits()
    results = {}
    for name, model in build_models(X_tr).items():
        try:
            model.fit(X_tr, y_tr)
        except Exception:
            continue
        p = model.predict(X_te)
        results[name] = {
            "model": model,
            "R2": r2_score(y_te, p),
            "MAE": mean_absolute_error(y_te, p),
            "RMSE": np.sqrt(mean_squared_error(y_te, p)),
            "pred": p,
        }
    return results, (X_tr, X_te, y_tr, y_te)


@st.cache_data(show_spinner="Running 5-fold cross-validation...")
def cv_metrics():
    X_tr, _, y_tr, _ = get_splits()
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}
    rows = []
    for name, pipe in build_models(X_tr).items():
        try:
            s = cross_validate(pipe, X_tr, y_tr, cv=kf, scoring=scoring)
        except Exception:
            continue
        rows.append({
            "Model": name,
            "R² (mean)": s["test_r2"].mean(),
            "R² (std)": s["test_r2"].std(),
            "MAE $": -s["test_mae"].mean(),
            "RMSE $": -s["test_rmse"].mean(),
        })
    return pd.DataFrame(rows).sort_values("R² (mean)", ascending=False).reset_index(drop=True)
