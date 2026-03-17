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

def run_group_comparison_explanation(ds, sens_attr: str, chart_dir: str, top_k: int = 6):
    X, y = dataset_to_xy(ds)

    df = X.copy()
    df["_label"] = y
    decomp_results = compute_explained_unexplained_disparity(df, sens_attr, top_k=top_k)
    cf_results = compute_counterfactual_flip_rate(ds, sens_attr)
    if sens_attr not in df.columns:
        return {
            "top_features": [],
            "comparison_chart": None,
            "shap_gap_features": [],
            "shap_gap_chart": None,
        }

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in [sens_attr, "_label"]]

    if not numeric_cols:
        return {
            "top_features": [],
            "comparison_chart": None,
            "shap_gap_features": [],
            "shap_gap_chart": None,
        }


    # Group feature comparison
   
    group_means = df.groupby(sens_attr)[numeric_cols].mean()

    disparity_scores = (group_means.max(axis=0) - group_means.min(axis=0)).sort_values(ascending=False)
    top_features = disparity_scores.head(top_k).index.tolist()

    comparison_file = safe_plot_filename("group_compare")
    comparison_path = os.path.join(chart_dir, comparison_file)

    plot_df = group_means[top_features].T

    ax = plot_df.plot(kind="bar", figsize=(12, 6))
    ax.set_title(f"Group comparison for top disparity-driving features ({sens_attr})")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Mean value")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(comparison_path)
    plt.close()

    explanation_rows = []
    for feat in top_features:
        vals = group_means[feat]
        max_group = vals.idxmax()
        min_group = vals.idxmin()
        gap = float(vals.max() - vals.min())

        explanation_rows.append({
            "feature": feat,
            "highest_group": str(max_group),
            "lowest_group": str(min_group),
            "gap": gap,
        })

    
    # Contrastive SHAP by group
 
    X_model = df[numeric_cols].copy()
    y_model = df["_label"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X_model, y_model, test_size=0.3, shuffle=False
    )

    sens_test = df.loc[X_test.index, sens_attr].reset_index(drop=True)

    clf = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(max_iter=2000))
    ])
    clf.fit(X_train, y_train)

    scaler = clf.named_steps["scaler"]
    lr = clf.named_steps["lr"]

    X_test_scaled = scaler.transform(X_test)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

    explainer = shap.LinearExplainer(lr, X_test_scaled_df)
    shap_values = explainer(X_test_scaled_df)

    shap_df = pd.DataFrame(shap_values.values, columns=X_test.columns)
    shap_df[sens_attr] = sens_test.values

    shap_group_means = shap_df.groupby(sens_attr)[numeric_cols].mean()

    shap_gap_scores = (shap_group_means.max(axis=0) - shap_group_means.min(axis=0)).sort_values(ascending=False)
    shap_top_features = shap_gap_scores.head(top_k)

    shap_gap_file = safe_plot_filename("shap_gap")
    shap_gap_path = os.path.join(chart_dir, shap_gap_file)

    plt.figure(figsize=(10, 6))
    plt.barh(
        shap_top_features.index[::-1],
        shap_top_features.values[::-1]
    )
    plt.title(f"Top SHAP contribution gaps by {sens_attr}")
    plt.xlabel("Absolute mean SHAP difference across groups")
    plt.tight_layout()
    plt.savefig(shap_gap_path)
    plt.close()

    shap_rows = []
    for feat in shap_top_features.index:
        vals = shap_group_means[feat]
        max_group = vals.idxmax()
        min_group = vals.idxmin()
        gap = float(vals.max() - vals.min())

        shap_rows.append({
            "feature": feat,
            "highest_group": str(max_group),
            "lowest_group": str(min_group),
            "gap": gap,
        })

    return {
        "top_features": explanation_rows,
        "comparison_chart": f"charts/{comparison_file}",
        "shap_gap_features": shap_rows,
        "shap_gap_chart": f"charts/{shap_gap_file}",
        "decomp_results": decomp_results,
        "counterfactual_results": cf_results,
    }