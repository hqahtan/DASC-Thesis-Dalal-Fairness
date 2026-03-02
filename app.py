import os
import uuid
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for
from aif360.metrics import BinaryLabelDatasetMetric

import matplotlib
matplotlib.use("Agg") 

import matplotlib.pyplot as plt

# AIF360 datasets that is available locally too!! 
from aif360.datasets import (
    AdultDataset,
    GermanDataset,
    CompasDataset,
    BankDataset,
    MEPSDataset19,
)

app = Flask(__name__)

CHART_DIR = os.path.join("static", "charts")
os.makedirs(CHART_DIR, exist_ok=True)


# key pair dataset
@dataclass(frozen=True)
class DatasetSpec:
    key: str
    label: str
    loader: callable 

def load_adult():
    return AdultDataset()

def load_german():
    return GermanDataset()

def load_compas():
    return CompasDataset()

def load_bank():
    return BankDataset()

def load_meps19():
    return MEPSDataset19()


DATASETS: List[DatasetSpec] = [
    DatasetSpec("adult", "Adult (Census Income)", load_adult),
    DatasetSpec("german", "German Credit", load_german),
    DatasetSpec("compas", "COMPAS", load_compas),
    DatasetSpec("bank", "Bank Marketing", load_bank),
    DatasetSpec("meps19", "MEPS 2019", load_meps19),

]
#for fast lookup by key
DATASET_MAP: Dict[str, DatasetSpec] = {d.key: d for d in DATASETS}

# some helpers 
def aif360_to_df(ds) -> pd.DataFrame:
    df = pd.DataFrame(ds.features, columns=list(ds.feature_names))
    df["_label"] = ds.labels.ravel()
    return df

def get_label_info(ds) -> Tuple[str, float]:
    label_name = ds.label_names[0] if getattr(ds, "label_names", None) else "_label"
    favorable = ds.favorable_label if hasattr(ds, "favorable_label") else 1
    return label_name, favorable

def safe_plot_filename(prefix: str) -> str:
    #generate a unique name each time!
    return f"{prefix}_{uuid.uuid4().hex}.png"


#Visualize data imbalance 
def plot_label_distribution(df: pd.DataFrame, favorable_value, out_path: str) -> None:
    # Mapping
    y = df["_label"].values
    fav = np.sum(y == favorable_value)
    unfav = len(y) - fav

    plt.figure()
    plt.bar(["Favorable", "Unfavorable"], [fav, unfav])
    plt.title("Label distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_sensitive_group_rates(
    df: pd.DataFrame,
    sens_attr: str,
    favorable_value,
    out_path: str
) -> None:
    
    if sens_attr not in df.columns:
        raise ValueError(f"Sensitive attr  '{sens_attr}' not there!! ")

    grp = (
        df.groupby(sens_attr)["_label"]
        .apply(lambda s: np.mean(s.values == favorable_value))
        .sort_index()
    )

    plt.figure()
    plt.bar([str(i) for i in grp.index], grp.values)
    plt.title(f"Favorable rate by {sens_attr}")
    plt.xlabel(sens_attr)
    plt.ylabel("P(y=favorable)")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def infer_sensitive_attributes(ds) -> List[str]:
    # looking for what senstive attrib exist
    names = getattr(ds, "protected_attribute_names", None)
    if names:
        return list(names)

    # in case nothing exists
    common_nm = ["sex", "gender", "race", "age"]
    return [c for c in common_nm if c in ds.feature_names]


def plot_single_hist(df: pd.DataFrame,out_path: str, top_k: int = 6) -> None:
    """
    Histograms of top-k variable features 
    """
    feats = df.drop(columns=["_label"], errors="ignore")
    feats = feats.select_dtypes(include=[np.number]) #Only numeric 

    stds = feats.std(axis=0, ddof=0).sort_values(ascending=False) #compute variability
    cols = [c for c in stds.index.tolist() if np.isfinite(stds[c])][:top_k]
    if not cols:
        # nothing to plot
        return

    # simple grid sizing
    n = len(cols)
    ncols = 3 #there cols per row
    nrows = int(np.ceil(n / ncols)) # how many rows we need

    fig = plt.figure(figsize=(10, 3 * nrows))
    for i, c in enumerate(cols, start=1):
        ax = fig.add_subplot(nrows, ncols, i)
        x = feats[c].values
        x = x[np.isfinite(x)]
        ax.hist(x, bins=20)
        ax.set_title(str(c), fontsize=10)
    fig.suptitle("Feature distributions", y=0.98)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)



def plot_sensitive_group_sizes(df: pd.DataFrame, sens_attr: str, out_path: str) -> None:
    """
    Shows group sizes for a sensitive attribute.
    """
    if sens_attr not in df.columns:
        raise ValueError(f"Sensitive attribute '{sens_attr}' not found in dataframe.")
    counts = df[sens_attr].value_counts(dropna=False).sort_index()

    plt.figure()
    plt.bar([str(i) for i in counts.index], counts.values)
    plt.title(f"Group sizes for {sens_attr}")
    plt.xlabel(sens_attr)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# Fairnes Meterics Helpers

METRIC_OPTIONS = [ #only for DataLevel
    ("stat_parity", "Statistical Parity Difference"),
    ("disp_impact", "Disparate Impact"),
    ("mean_diff", "Mean Difference"),
    ("base_rate_u", "Base Rate (Unprivileged)"),
    ("base_rate_p", "Base Rate (Privileged)"),
    ("base_rate_diff", "Base Rate Difference (U - P)"),
]

def get_attr_values(df: pd.DataFrame, attr: str) -> List[float]:
    vals = sorted(pd.unique(df[attr].dropna()))
    # cast to python scalars
    return [float(v) for v in vals]

def compute_dataset_fairness_metrics(ds, df: pd.DataFrame, sens_attr: str, priv_value: float, selected_metric_keys: List[str]) -> Dict[str, float]:
    """
    Dataset-level fairness metrics on true labels 
    """
    values = get_attr_values(df, sens_attr)
    if priv_value not in values:
        raise ValueError(f"priv_value={priv_value} not in values for {sens_attr}: {values}")


    unpriv_values = [v for v in values if v != priv_value]
  
    unprivileged_groups = [{sens_attr: v} for v in unpriv_values]
    privileged_groups = [{sens_attr: priv_value}]

    m = BinaryLabelDatasetMetric(
        ds,
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups
    )

    out: Dict[str, float] = {}

    # AIF360 returns floats; keep them raw for display
    for key in selected_metric_keys:
        if key == "stat_parity":
            out[key] = float(m.statistical_parity_difference())
        elif key == "disp_impact":
            out[key] = float(m.disparate_impact())
        elif key == "mean_diff":
            out[key] = float(m.mean_difference())
        elif key == "base_rate_u":
            out[key] = float(m.base_rate(privileged=False))
        elif key == "base_rate_p":
            out[key] = float(m.base_rate(privileged=True))
        elif key == "base_rate_diff":
            br_u = float(m.base_rate(privileged=False))
            br_p = float(m.base_rate(privileged=True))
            out[key] = float(br_u - br_p)

    return out

def metric_label(metric_key: str) -> str:
    return dict(METRIC_OPTIONS).get(metric_key, metric_key)

# Flask routes

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", datasets=DATASETS)

@app.route("/dataset", methods=["GET"])
def dataset_view():
    key = request.args.get("key")
    if not key or key not in DATASET_MAP:
        return redirect(url_for("index"))

    spec = DATASET_MAP[key]
    ds = spec.loader()
    df = aif360_to_df(ds)
    label_name, favorable_value = get_label_info(ds)

    sensitiv_attrs = infer_sensitive_attributes(ds)
  
    
    hists_chart = safe_plot_filename("feature_hists")
    hists_chart_path = os.path.join(CHART_DIR, hists_chart)
    plot_single_hist(df, hists_chart_path, top_k=6)


    group_sizes_chart = None
    default_sens = sensitiv_attrs[0] if sensitiv_attrs else None

    

    sens_chart = None
    if default_sens:
        group_sizes_chart = safe_plot_filename("sens_groupsizes")
        group_sizes_chart_path = os.path.join(CHART_DIR, group_sizes_chart)
        plot_sensitive_group_sizes(df, default_sens, group_sizes_chart_path)

   # all charts are here
    charts = {}

    label_chart = safe_plot_filename("labeldist")
    label_chart_path = os.path.join(CHART_DIR, label_chart)


    plot_label_distribution(df, favorable_value, label_chart_path)
    charts["labeldist"] = f"charts/{label_chart}"

    

    if default_sens:
        sens_chart = safe_plot_filename("sensrate")
        sens_chart_path = os.path.join(CHART_DIR, sens_chart)
        plot_sensitive_group_rates(df, default_sens, favorable_value, sens_chart_path)

    return render_template(
        "dataset.html",
        dataset_key=key,
        dataset_label=spec.label,
        n_rows=len(df),
        n_features=len(ds.feature_names),
        label_name=label_name,
        favorable_value=favorable_value,
        sens_attrs=sensitiv_attrs,
        selected_sens=default_sens,
        label_chart=charts["labeldist"],
        sens_chart=(f"charts/{sens_chart}" if sens_chart else None),
        feature_hists_chart=f"charts/{hists_chart}",
        sens_groupsizes_chart=(f"charts/{group_sizes_chart}" if group_sizes_chart else None),
    )

@app.route("/analyze", methods=["POST"])
def analyze():
    
    priv_value_raw = request.form.get("priv_value")
  
    key = request.form.get("dataset_key")
    sens_attr = request.form.get("sens_attr")

    if not key or key not in DATASET_MAP:
        return redirect(url_for("index"))

    spec = DATASET_MAP[key]
    ds = spec.loader()
    df = aif360_to_df(ds)
    label_name, favorable_value = get_label_info(ds)
    



    hists_chart = safe_plot_filename("feature_hists")
    hists_chart = safe_plot_filename("feature_hists")
    plot_single_hist(df, os.path.join(CHART_DIR, hists_chart), top_k=6)



    group_sizes_chart = None
    if sens_attr and sens_attr in df.columns:
        group_sizes_chart = safe_plot_filename("sens_groupsizes")
        plot_sensitive_group_sizes(df, sens_attr, os.path.join(CHART_DIR, group_sizes_chart))
   

    sens_attrs = infer_sensitive_attributes(ds)

    # charts again
    label_chart = safe_plot_filename("labeldist")
    plot_label_distribution(df, favorable_value, os.path.join(CHART_DIR, label_chart))

    sens_chart = None
    if sens_attr and sens_attr in df.columns:
        sens_chart = safe_plot_filename("sensrate")
        plot_sensitive_group_rates(
            df, sens_attr, favorable_value, os.path.join(CHART_DIR, sens_chart)
        )


    metric_results = None
    attr_values = []
    priv_value = None

    if sens_attr and sens_attr in df.columns:
        attr_values = get_attr_values(df, sens_attr)
        if priv_value_raw is not None and priv_value_raw != "":
            priv_value = float(priv_value_raw)
        else:
            priv_value = attr_values[-1] if attr_values else None

     
    return render_template(
        "dataset.html",
        dataset_key=key,
        dataset_label=spec.label,
        n_rows=len(df),
        n_features=len(ds.feature_names),
        label_name=ds.label_names[0],
        favorable_value=favorable_value,
        sens_attrs=sens_attrs,
        selected_sens=sens_attr,
        label_chart=f"charts/{label_chart}",
        sens_chart=(f"charts/{sens_chart}" if sens_chart else None),
  
        feature_hists_chart=f"charts/{hists_chart}",
        sens_groupsizes_chart=(f"charts/{group_sizes_chart}" if group_sizes_chart else None),
        metric_options=METRIC_OPTIONS,
        selected_metrics=selected_metrics,
        metric_results=metric_results,
        attr_values=attr_values,
        priv_value=priv_value,
    )

@app.route("/metrics", methods=["GET"])
def metrics_view():
    key = request.args.get("key")
    if not key or key not in DATASET_MAP:
        return redirect(url_for("index"))

    spec = DATASET_MAP[key]
    ds = spec.loader()
    df = aif360_to_df(ds)

    sens_attrs = infer_sensitive_attributes(ds)
    default_sens = sens_attrs[0] if sens_attrs else None

    attr_values = get_attr_values(df, default_sens) if default_sens else []
    default_priv_value = attr_values[-1] if attr_values else None

    return render_template(
        "metrics.html",
        dataset_key=key,
        dataset_label=spec.label,
        sens_attrs=sens_attrs,
        selected_sens=default_sens,
        attr_values=attr_values,
        priv_value=default_priv_value,
        metric_options=METRIC_OPTIONS,
        selected_metrics=[],
        metric_results=None,
    )
@app.route("/metrics/run", methods=["POST"])
def metrics_run():
    key = request.form.get("dataset_key")
    sens_attr = request.form.get("sens_attr")
    priv_value_raw = request.form.get("priv_value")
    selected_metrics = request.form.getlist("metrics")

    if not key or key not in DATASET_MAP:
        return redirect(url_for("index"))

    spec = DATASET_MAP[key]
    ds = spec.loader()
    df = aif360_to_df(ds)

    sens_attrs = infer_sensitive_attributes(ds)

    attr_values = get_attr_values(df, sens_attr) if sens_attr and sens_attr in df.columns else []
    priv_value = float(priv_value_raw) if priv_value_raw not in (None, "") else (attr_values[-1] if attr_values else None)

    metric_results = None
    if sens_attr and sens_attr in df.columns and priv_value is not None and selected_metrics:
        metric_results = compute_dataset_fairness_metrics(
            ds=ds,
            df=df,
            sens_attr=sens_attr,
            priv_value=priv_value,
            selected_metric_keys=selected_metrics
        )

    return render_template(
        "metrics.html",
        dataset_key=key,
        dataset_label=spec.label,
        sens_attrs=sens_attrs,
        selected_sens=sens_attr,
        attr_values=attr_values,
        priv_value=priv_value,
        metric_options=METRIC_OPTIONS,
        selected_metrics=selected_metrics,
        metric_results=metric_results,
    )




if __name__ == "__main__":
    app.run(debug=True)