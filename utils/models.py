import numpy as np
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from utils.data import get_splits, build_preprocessor

def _pipe(model, X):
    return Pipeline([("prep", build_preprocessor(X)), ("model", model)])

@st.cache_resource
def train_models():
    X_tr, X_te, y_tr, y_te = get_splits()
    models = {
        "Linear Regression": _pipe(LinearRegression(), X_tr),
        "Random Forest": _pipe(RandomForestRegressor(n_estimators=300, random_state=42), X_tr),
        "XGBoost": _pipe(XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, random_state=42), X_tr),
        # Person 3: add "DNN" (Keras) and "TabPFN" (TabPFNRegressor) here
    }
    results = {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        results[name] = {"model": m, "R2": r2_score(y_te, p),
                         "MAE": mean_absolute_error(y_te, p),
                         "RMSE": np.sqrt(mean_squared_error(y_te, p)), "pred": p}
    return results, (X_tr, X_te, y_tr, y_te)
