import os
import uuid
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


import plotly.express as px
import plotly.graph_objects as go

CAUSAL_LABEL_COLORS = {
    "Explainable":     "#2ecc71",  # green
    "Not Explainable": "#e74c3c",  # red
    "Uncertain":       "#3498db",  # blue
}

def dataset_to_xy(ds):
    X = pd.DataFrame(ds.features, columns=list(ds.feature_names))
    y = pd.Series(ds.labels.ravel(), name="label").astype("int64")
    return X, y


def safe_plot_filename(prefix: str) -> str:
    
    return f"{prefix}_{uuid.uuid4().hex}.png"


def classify_disparity(mean_gap_norm: float, label_corr: float, 
                       proxy_corr: float) -> str:
    """
    mean_gap_norm: normalised gap (0-1)
    label_corr:  absul correlation with outcome label
    proxy_corr:   absul correlation with sensitive attribute
    """
    if proxy_corr > 0.15:
        return "Proxy Risk"
    if mean_gap_norm > 0.3 and label_corr > 0.1:
        return "Potentially Problematic"
    return "Justified"


def run_group_disparity_explanation(ds, sens_attr: str, chart_dir: str, top_k: int = 10):
    # The main logic is here 
    X, y = dataset_to_xy(ds)

    df = X.copy()
    df["_label"] = y

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in [sens_attr, "_label"]]

    if sens_attr not in df.columns:
        return {"top_features": [], "group_chart": None}

    # 1. Mean gap calculation
    group_means = df.groupby(sens_attr)[numeric_cols].mean() #get unique group means for each feature
    disparity_scores = (
        group_means.max(axis=0) - group_means.min(axis=0)
    ).sort_values(ascending=False)
    top_features = disparity_scores.head(top_k)

    # normalise gaps to 0-1 for classifier
    max_gap = top_features.max() if top_features.max() > 0 else 1.0

    # 2. Correlation with label and sensitive attribute
    label_corrs = {}
    proxy_corrs = {}
    for feat in top_features.index:
        x = df[feat].values
        lbl = df["_label"].values
        prot = df[sens_attr].values

        if np.std(x) == 0: # if feature is constant, correlation is just 0
            label_corrs[feat] = 0.0
            proxy_corrs[feat] = 0.0
        else: # compute correlations using Pearson correlation coefficient
            lc = np.corrcoef(x, lbl)[0, 1]
            pc = np.corrcoef(x, prot)[0, 1]
            label_corrs[feat] = float(abs(lc)) if np.isfinite(lc) else 0.0
            proxy_corrs[feat] = float(abs(pc)) if np.isfinite(pc) else 0.0

    # Group mean
    group_vals = {}
    group_keys = sorted(df[sens_attr].unique()) #unique group values for sensitive attribute ( it is binary)
    for feat in top_features.index:
        group_vals[feat] = {
            str(int(g)): float(df[df[sens_attr] == g][feat].mean())#only the mean of each group here 
            for g in group_keys
        }

    # outcome rate 
    group_outcome = []
    favorable = float(getattr(ds, "favorable_label", 1))
    for g in group_keys:
        sub = df[df[sens_attr] == g]
        group_outcome.append({
            "group": int(g),
            "count": int(len(sub)),
            "positive_rate": float((sub["_label"] == favorable).mean()),
            "positive_count": int((sub["_label"] == favorable).sum()),
        })


    disparity_rows = []
    for feat in top_features.index:
        gap = float(top_features[feat])
        gap_norm = gap / max_gap
        lc = label_corrs[feat]
        pc = proxy_corrs[feat]
        disparity_rows.append({ # create a row for each feature with the relevant metrics
            "feature":        feat,
            "mean_gap":       gap,
            "label_corr":     lc,
            "proxy_corr":     pc,
            "classification": classify_disparity(gap_norm, lc, pc),
            "group_means":    group_vals[feat],
        })



    #not used any more, but it creating a bug once I delete it! 
    chart_file = safe_plot_filename("group_disparity")
    chart_path = os.path.join(chart_dir, chart_file)
    plt.figure(figsize=(10, 6))
    plt.barh(
        [r["feature"] for r in disparity_rows[::-1]],
        [r["mean_gap"] for r in disparity_rows[::-1]],
    )
    plt.title(f"Top feature disparities by {sens_attr}")
    plt.xlabel("Absolute mean difference across groups")
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close()




    return {
        "top_features":     disparity_rows,
        "group_keys":       [int(g) for g in group_keys],
        "group_outcome":    group_outcome,
        "group_chart":      f"charts/{chart_file}",
    }



def build_causal_gap_visuals(causal_results: dict) -> dict:

    visuals = {}


    examples = causal_results.get("all_examples")

    if examples is None: # to solve an earlier bug
        examples = causal_results.get("examples", [])

    df = pd.DataFrame(examples)

    if df.empty:
        return visuals

    if "label" not in df.columns and "explainability_label" in df.columns:
        df["label"] = df["explainability_label"] # this to solve a bug between the modules, it can be cleaned later 


    for col in ["causal_gap", "pred_actual", "pred_counterfactual"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


    # a new clean dataframe and dropna
    gap_df = df.dropna(subset=["causal_gap"]) if "causal_gap" in df.columns else pd.DataFrame()

    if not gap_df.empty:
        fig_gap = px.histogram( # the distribution of the causal gap
            gap_df,
            x="causal_gap",
            nbins=40,
            color="label" if "label" in gap_df.columns else None,
            color_discrete_map=CAUSAL_LABEL_COLORS,
            title="Causal Gap Distribution",
        )
        fig_gap.update_layout(margin=dict(l=20, r=20, t=50, b=20))

        visuals["gap_hist"] = fig_gap.to_html( # to html
            full_html=False,
            include_plotlyjs="cdn",
        )

    scatter_cols = ["pred_actual", "pred_counterfactual"]

    if all(c in df.columns for c in scatter_cols): # check if the columns exist in the dataframe
        scatter_df = df.dropna(subset=scatter_cols)

        if not scatter_df.empty:
            fig_scatter = px.scatter( # Plotly scatter chart
                scatter_df,
                x="pred_actual",
                y="pred_counterfactual",
                color="label" if "label" in scatter_df.columns else None,
                color_discrete_map=CAUSAL_LABEL_COLORS,
                title="Actual vs Counterfactual Predictions",
                hover_data=[ # not very useful, but it is here for debugging
                    c for c in [
                        "causal_gap",
                        "label",
                        "pred_actual",
                        "pred_counterfactual",
                    ]
                    if c in scatter_df.columns
                ],
                opacity=0.35,
            )

            fig_scatter.add_shape( # the diagonal line
                type="line",
                x0=0,
                y0=0,
                x1=1,
                y1=1,
                line=dict(dash="dash"),
            )

            fig_scatter.update_layout(margin=dict(l=20, r=20, t=50, b=20))

            visuals["scatter"] = fig_scatter.to_html(
                full_html=False,
                include_plotlyjs=False,
            )


    label_counts = causal_results.get("label_counts", {}) # the dount chart for the explainability label distribution

    if not label_counts and "label" in df.columns:
        label_counts = df["label"].value_counts().to_dict()

    if label_counts:
        df_labels = pd.DataFrame({
            "label": list(label_counts.keys()),
            "count": list(label_counts.values()),
        })

        fig_donut = px.pie(
            df_labels,
            names="label",
            values="count",
            color="label",
            color_discrete_map=CAUSAL_LABEL_COLORS,
            hole=0.55,
            title="Explainability Label Distribution",
        )

        fig_donut.update_layout(margin=dict(l=20, r=20, t=50, b=20))

        visuals["label_donut"] = fig_donut.to_html(
            full_html=False,
            include_plotlyjs=False,
        )

    return visuals

