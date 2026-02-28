import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder

def create_features(df):
    # Ensure datetime format and keep true time order for downstream split.
    work_df = df.copy()
    work_df["Date"] = pd.to_datetime(work_df["Date"], errors="coerce")
    work_df = work_df.dropna(subset=["Date", "Amount", "Boxes Shipped"]).sort_values("Date")

    # 1. Date-derived features
    work_df["Month"] = work_df["Date"].dt.month
    work_df["DayOfWeek"] = work_df["Date"].dt.dayofweek
    work_df["DayOfMonth"] = work_df["Date"].dt.day
    work_df["WeekOfYear"] = work_df["Date"].dt.isocalendar().week.astype(int)
    work_df["Quarter"] = work_df["Date"].dt.quarter
    work_df["Is_Weekend"] = (work_df["Date"].dt.dayofweek >= 5).astype(int)

    # Cyclical representation for monthly seasonality.
    work_df["Month_Sin"] = np.sin(2 * np.pi * work_df["Month"] / 12.0)
    work_df["Month_Cos"] = np.cos(2 * np.pi * work_df["Month"] / 12.0)

    # 2. Feature/target split
    target = work_df["Amount"]
    features_numeric = work_df[
        [
            "Boxes Shipped",
            "Month",
            "DayOfWeek",
            "DayOfMonth",
            "WeekOfYear",
            "Quarter",
            "Is_Weekend",
            "Month_Sin",
            "Month_Cos",
        ]
    ]
    features_categorial = work_df[["Country", "Product", "Sales Person"]]

    # 3. One-hot encoding for categorical columns
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoded_cats = encoder.fit_transform(features_categorial)
    encoded_df = pd.DataFrame(
        encoded_cats,
        columns=encoder.get_feature_names_out(["Country", "Product", "Sales Person"]),
        index=work_df.index,
    )

    X = pd.concat([features_numeric, encoded_df], axis=1)
    y = target
    return X, y
