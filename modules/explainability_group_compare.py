import os
import uuid
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

def dataset_to_xy(ds):
    X = pd.DataFrame(ds.features, columns=list(ds.feature_names))
    y = pd.Series(ds.labels.ravel(), name="label").astype("int64")
    return X, y


def safe_plot_filename(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}.png"


def compute_explained_unexplained_disparity(df: pd.DataFrame, sens_attr: str, top_k: int = 6):
    """
    Oaxaca-style decomposition 
      total gap = explained gap + unexplained gap (average label in group 1 minus average label in group 0)

    We fit separate linear models by group on the true label and decompose the mean gap.
    """
    if sens_attr not in df.columns:
        return None

    groups = sorted(df[sens_attr].dropna().unique().tolist())
   

    g0, g1 = groups[0], groups[1]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in [sens_attr, "_label"]]

    if not feature_cols:
        return None

    # df for each group
    df0 = df[df[sens_attr] == g0].copy()
    df1 = df[df[sens_attr] == g1].copy()

    X0 = df0[feature_cols].copy()
    X1 = df1[feature_cols].copy()
    y0 = df0["_label"].astype(float)
    y1 = df1["_label"].astype(float)

    X0c = sm.add_constant(X0, has_constant="add")
    X1c = sm.add_constant(X1, has_constant="add")

    model0 = sm.OLS(y0, X0c).fit()
    model1 = sm.OLS(y1, X1c).fit()

    mean_x0 = X0.mean()
    mean_x1 = X1.mean()

    # total gap in average label
    total_gap = float(y1.mean() - y0.mean())

    # use group 0 coefficients as reference
    beta0 = model0.params.drop("const", errors="ignore")
    intercept_gap = float(model1.params.get("const", 0.0) - model0.params.get("const", 0.0))

    explained_by_feature = ((mean_x1 - mean_x0) * beta0).sort_values(
        key=lambda s: s.abs(), ascending=False
    )

    explained_gap = float(explained_by_feature.sum())
    unexplained_gap = float(total_gap - explained_gap)

    top_rows = []
    for feat, val in explained_by_feature.head(top_k).items():
        top_rows.append({
            "feature": feat,
            "contribution": float(val),
        })

    return {
        "group_a": str(g0),
        "group_b": str(g1),
        "total_gap": total_gap,
        "explained_gap": explained_gap,
        "unexplained_gap": unexplained_gap,
        "top_explained_features": top_rows,
        "intercept_gap": intercept_gap,
    }


def compute_counterfactual_flip_rate(ds, sens_attr: str, sample_size: int = 500):
    """
    Tests whether changing only the protected attribute changes predictions.
    """

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    import numpy as np
    import pandas as pd

    X = pd.DataFrame(ds.features, columns=list(ds.feature_names))
    y = pd.Series(ds.labels.ravel(), name="label")

    if sens_attr not in X.columns:
        return None

    model = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(max_iter=2000))
    ])

    model.fit(X, y)

    # sample subset for speed
    if len(X) > sample_size:
        idx = np.random.choice(len(X), sample_size, replace=False)
        X_sample = X.iloc[idx].copy()
    else:
        X_sample = X.copy()

    original_preds = model.predict(X_sample)

    X_cf = X_sample.copy()

    unique_groups = sorted(X_cf[sens_attr].unique())

    g0, g1 = unique_groups

    # flip the protected attribute
    X_cf[sens_attr] = X_cf[sens_attr].apply(lambda x: g1 if x == g0 else g0)

    cf_preds = model.predict(X_cf)

    flips = (original_preds != cf_preds).sum()
    flip_rate = flips / len(X_sample)

    return {
        "sample_size": len(X_sample),
        "flip_count": int(flips),
        "flip_rate": float(flip_rate),
        "group_a": str(g0),
        "group_b": str(g1),
    }
