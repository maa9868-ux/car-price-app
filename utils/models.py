import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from utils.data import build_preprocessor, get_splits

try:
    os.environ["HF_TOKEN"] = st.secrets["HF_TOKEN"]
except Exception:
    pass

try:
    from tabpfn import TabPFNRegressor
    TABPFN_OK = True
    TABPFN_IMPORT_ERROR = None
except Exception as e:
    TABPFN_OK = False
    TABPFN_IMPORT_ERROR = repr(e)

RANDOM_STATE = 42
N_FOLDS = 5


class ToDense(TransformerMixin, BaseEstimator):
    """Turn sparse one-hot output into a dense array (Keras and TabPFN need dense input)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


class KerasDNNRegressor(BaseEstimator, RegressorMixin):
    """A Keras feed-forward network wrapped so it works inside a sklearn Pipeline.

    The price is standardised before training and converted back afterwards,
    because prices are in the tens of thousands and would make training unstable.
    """

    def __init__(self, epochs=200, batch_size=16, random_state=RANDOM_STATE):
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y):
        import tensorflow as tf

        X = np.asarray(X, dtype="float32")
        y = np.asarray(y, dtype="float32").reshape(-1, 1)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std())
        y_scaled = (y - self.y_mean_) / self.y_std_

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.random_state)
        self.model_ = tf.keras.Sequential([
            tf.keras.Input(shape=(X.shape[1],)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1),
        ])
        self.model_.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
        self.model_.fit(
            X, y_scaled,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="loss", patience=30, restore_best_weights=True)],
        )
        return self

    def predict(self, X):
        X = np.asarray(X, dtype="float32")
        scaled = self.model_.predict(X, verbose=0).ravel()
        return scaled * self.y_std_ + self.y_mean_


def _pipe(model, X, dense=False):
    steps = [("prep", build_preprocessor(X))]
    if dense:
        steps.append(("dense", ToDense()))
    steps.append(("model", model))
    return Pipeline(steps)


def build_models(X):
    """Fresh, unfitted pipelines for every model. X is only used to detect column types."""
    models = {
        "Linear Regression": _pipe(LinearRegression(), X),
        "Random Forest": _pipe(RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE), X),
        "XGBoost": _pipe(
            XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE), X
        ),
        "DNN": _pipe(KerasDNNRegressor(), X, dense=True),
    }
    if TABPFN_OK:
        models["TabPFN"] = _pipe(TabPFNRegressor(random_state=RANDOM_STATE), X, dense=True)
    return models


@st.cache_resource
def train_models():
    """Fit every model on the training split and score it on the test split.
    Any model that fails to train is skipped, so the app still runs."""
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
    """5-fold CV on the training split only. Models that fail are left out."""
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
