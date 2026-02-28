import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, r2_score

def train_model(X, y):
    # 1. Time-based split (80% train, 20% test)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # 2. Baseline (Media)
    y_pred_baseline = np.full_like(y_test, y_train.mean())
    print(f"--- Baseline MAE: {mean_absolute_error(y_test, y_pred_baseline):.2f} ---")

    # 3. Time-series CV + tuning pentru HistGradientBoostingRegressor
    tscv = TimeSeriesSplit(n_splits=5)
    base_model = HistGradientBoostingRegressor(random_state=42, loss="squared_error")
    param_dist = {
        "max_iter": [200, 300, 500, 700],
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "max_leaf_nodes": [15, 31, 63, 127],
        "min_samples_leaf": [10, 20, 40, 80],
        "l2_regularization": [0.0, 0.01, 0.05, 0.1],
        "max_bins": [64, 128, 255],
    }
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=24,
        scoring="r2",
        cv=tscv,
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    gb_model = search.best_estimator_
    print(f"Best CV R2: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")

    # 4. Final training on full train split
    gb_model.fit(X_train, y_train)
    
    # 5. Final holdout score
    y_pred_gb = gb_model.predict(X_test)
    print(f"Final GB R2 Score (Test Set): {r2_score(y_test, y_pred_gb):.4f}")

    return gb_model, X_test, y_test
