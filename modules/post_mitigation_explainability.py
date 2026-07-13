import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from modules.mitigation_algorithms import (
    get_mitigation_split,
    run_baseline_for_mitigation,
    run_lfr_with_predictions,
    run_gsr_with_predictions,
    run_roc_with_predictions,
    fairness_row,
)

# reuse ssome explainability code from the causal gap module
from modules.explainability_causal_variants import (
    run_causal_gap_seed_ensemble,
    run_causal_gap_neural_net,
    run_causal_gap_feature_strategy,
)
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import plotly.express as px
import plotly.graph_objects as go
# for better reporting 
def summarize_prediction_changes(audit_df: pd.DataFrame) -> dict:
    total = len(audit_df)
    changed = int(audit_df["changed_by_mitigation"].sum())

    changed_df = audit_df[audit_df["changed_by_mitigation"] == 1].copy()

    # counting specific flips
    flip_0_to_1 = int(((changed_df["baseline_pred"] == 0) & (changed_df["mitigated_pred"] == 1)).sum())
    flip_1_to_0 = int(((changed_df["baseline_pred"] == 1) & (changed_df["mitigated_pred"] == 0)).sum())

    return {
        "n_total": int(total),
        "n_changed": changed,
        "change_rate": float(changed / total) if total else 0.0,
        "flip_0_to_1": flip_0_to_1,
        "flip_1_to_0": flip_1_to_0,
    }


def compute_group_change_summary(X_test, audit_df: pd.DataFrame, prot_attr: str) -> list[dict]:
    # this should be ( index, prot_attr ) 
    if isinstance(X_test.index, pd.MultiIndex):
        prot_values = X_test.index.get_level_values(prot_attr)

    group_df = audit_df.copy()
    group_df[prot_attr] = np.asarray(prot_values)

    rows = []

    # some group level matrix
    for g, sub in group_df.groupby(prot_attr):
        baseline_rate = float((sub["baseline_pred"] == 1).mean())
        mitigated_rate = float((sub["mitigated_pred"] == 1).mean())
        changed_rate = float((sub["changed_by_mitigation"] == 1).mean())

        rows.append({
            "group": g,
            "count": int(len(sub)),
            "baseline_positive_rate": baseline_rate,
            "mitigated_positive_rate": mitigated_rate,
            "rate_delta": mitigated_rate - baseline_rate,
            "changed_rate": changed_rate,
        })

    return rows


def compare_fairness_before_after(y_test, baseline_pred, mitigated_pred, prot_attr: str) -> dict:
    before = fairness_row(y_test, baseline_pred, prot_attr) #using the baseline model 
    after = fairness_row(y_test, mitigated_pred, prot_attr)  #using the mitigated model 

    delta = {}
    for k in before.keys():
        try:
            delta[k] = float(after[k]) - float(before[k])
        except Exception:
            delta[k] = None

    return {
        "before": before,
        "after": after,
        "delta": delta,
    }


def build_expl(fairness_comparison: dict, change_summary: dict, group_summary: list[dict]) -> list[str]:
    lines = []

    spd_before = fairness_comparison["before"].get("SP (stat parity diff)")
    spd_after = fairness_comparison["after"].get("SP (stat parity diff)")
    acc_before = fairness_comparison["before"].get("Accuracy")
    acc_after = fairness_comparison["after"].get("Accuracy")

    if spd_before is not None and spd_after is not None:
        # basic statment to explain the changes
        if abs(spd_after) < abs(spd_before):
            lines.append(
                f"Mitigation improved statistical parity difference from {spd_before:.4f} to {spd_after:.4f}."
            )
        elif abs(spd_after) > abs(spd_before):
            lines.append(
                f"Mitigation worsened statistical parity difference from {spd_before:.4f} to {spd_after:.4f}."
            )
        else:
            lines.append(
                f"Mitigation left statistical parity difference unchanged at {spd_after:.4f}."
            )

    if acc_before is not None and acc_after is not None:
        diff = acc_after - acc_before
        if diff > 0:
            lines.append(f"Accuracy improved slightly from {acc_before:.4f} to {acc_after:.4f}.")
        elif diff < 0:
            lines.append(f"Accuracy decreased from {acc_before:.4f} to {acc_after:.4f}.")
        else:
            lines.append(f"Accuracy stayed the same at {acc_after:.4f}.")

    lines.append(
        f"The mitigation changed {change_summary['n_changed']} out of {change_summary['n_total']} predictions "
        f"({change_summary['change_rate']:.2%})."
    )

    if change_summary["flip_0_to_1"] > change_summary["flip_1_to_0"]:
        lines.append("Most changes converted unfavorable predictions into favorable ones.")
    elif change_summary["flip_1_to_0"] > change_summary["flip_0_to_1"]:
        lines.append("Most changes converted favorable predictions into unfavorable ones.")
    else:
        lines.append("The changes were balanced across both flip directions.")

    if group_summary:
        most_changed = max(group_summary, key=lambda x: x["changed_rate"])
        lines.append(
            f"Group {most_changed['group']} was affected the most, with {most_changed['changed_rate']:.2%} "
            f"of its predictions changed."
        )

    return lines


def run_post_mitigation_explainability(
    ds,
    prot_attr: str,
    mitigation_key: str,
    explain_method: str = "logreg",
    feature_attr_method: str = "none",
    chart_dir: str | None = None,
    threshold: float = 0.05,
    feature_limit: int = 12,
    sens_weight: float = 1.0,

    
):
    
    X_train, X_test, y_train, y_test = get_mitigation_split(ds, prot_attr)
    baseline = run_baseline_for_mitigation(X_train, X_test, y_train, y_test)

    if mitigation_key == "lfr":
        mitig = run_lfr_with_predictions(ds, prot_attr)
    elif mitigation_key == "gsr":
        mitig = run_gsr_with_predictions(ds, prot_attr)
    elif mitigation_key == "roc":
        mitig = run_roc_with_predictions(ds, prot_attr)

    # this is for reporting
    fairness_comparison = compare_fairness_before_after(
        y_test=y_test,
        baseline_pred=baseline["y_pred"],
        mitigated_pred=mitig["audit_df"]["mitigated_pred"],
        prot_attr=prot_attr,
    )

    change_summary = summarize_prediction_changes(mitig["audit_df"])
    group_summary = compute_group_change_summary(X_test, mitig["audit_df"], prot_attr)
    narrative = build_expl(fairness_comparison, change_summary, group_summary)

    explanation_result = None


    # if explain_method == "logreg":
    #     explanation_result = run_causal_gap_seed_ensemble(
    #         ds=ds,
    #         sens_attr=prot_attr,
    #         chart_dir=chart_dir,
    #         threshold=threshold,
    #     )
    # elif explain_method == "nn":
    #     explanation_result = run_causal_gap_neural_net(
    #         ds=ds,
    #         sens_attr=prot_attr,
    #         chart_dir=chart_dir,
    #         threshold=threshold,
    #     )
    # elif explain_method == "feature":
    #     explanation_result = run_causal_gap_feature_strategy(
    #         ds=ds,
    #         sens_attr=prot_attr,
    #         chart_dir=chart_dir,
    #         threshold=threshold,
    #         feature_limit=feature_limit,
    #         sens_weight=sens_weight,
    #     )

    visuals = {}

    # if explanation_result:
    #     visuals.update(build_explainability_visuals(explanation_result))

    group_chart = build_group_impact_chart(group_summary)


    if group_chart:
        visuals["group_impact"] = group_chart



    feature_attr_result = None

    if feature_attr_method == "shap":
        feature_attr_result = run_shap_surrogate_explanation(
            ds=ds,
            prot_attr=prot_attr,
            mitigation_key=mitigation_key,
            top_k=10,
        )
    elif feature_attr_method == "lime":
        feature_attr_result = run_lime_surrogate_explanation(
            ds=ds,
            prot_attr=prot_attr,
            mitigation_key=mitigation_key,
            top_k=8,
        )

    if feature_attr_result:
        if feature_attr_result.get("global_chart"):
            visuals["shap_global"] = feature_attr_result["global_chart"]
        if feature_attr_result.get("local_chart"):
            if feature_attr_result["method"] == "shap":
                visuals["shap_local"] = feature_attr_result["local_chart"]
            elif feature_attr_result["method"] == "lime":
                visuals["lime_local"] = feature_attr_result["local_chart"]


    # interaction_result = None

    # if feature_attr_method == "shap":
    #     try:
    #         interaction_result = run_fairness_explainability_interaction(
    #             ds=ds,
    #             prot_attr=prot_attr,
    #             mitigation_key=mitigation_key,
    #             threshold=threshold,
    #         )
    #     except Exception:
    #         interaction_result = None



    gap_before_after = None
    # try:
    #     gap_before_after = run_gap_before_after(
    #         ds=ds,
    #         prot_attr=prot_attr,
    #         mitigation_key=mitigation_key,
    #         threshold=threshold,
    #     )
    # except Exception:
    #     gap_before_after = None




    proxy_risk = None



    per_group_shap = None
    if feature_attr_method == "shap":
        try:
            per_group_shap = run_per_group_shap(
                ds=ds, prot_attr=prot_attr, mitigation_key=mitigation_key,
            )
        except Exception:
            per_group_shap = None

  
    decision_boundary = None
    try:
        decision_boundary = run_decision_boundary_shift(ds=ds, prot_attr=prot_attr)
    except Exception:
        decision_boundary = None


    change_explorer = None



    tradeoff_curve = None # fairness and accuracy tradeoff curve
    try:
        tradeoff_curve = run_fairness_accuracy_tradeoff(
            ds=ds, prot_attr=prot_attr,
        )
    except Exception:
        tradeoff_curve = None

    case_text = None

    if feature_attr_result and "row_index" in feature_attr_result:
        case_text = build_case_explanation_from_index(
            ds,
            prot_attr,
            mitigation_key,
            feature_attr_result["row_index"]
        )
    return {
        "fairness_comparison": fairness_comparison,
        "change_summary": change_summary,
        "group_summary": group_summary,
        "narrative": narrative,
        "audit_df_head": mitig["audit_df"].head(20).to_dict(orient="records"),
        "mitigation_debug": mitig.get("debug"),
        "explanation_result": explanation_result,
        "feature_attr_result": feature_attr_result,
        "visuals": visuals,
        "case_explanation": case_text,
     
        "gap_before_after": gap_before_after,
         "proxy_risk":        proxy_risk,
        "per_group_shap":    per_group_shap,
        "decision_boundary": decision_boundary,
        "change_explorer":   change_explorer,
        "tradeoff_curve":    tradeoff_curve,
        }




def build_group_impact_chart(group_summary: list[dict]) -> str | None:
    if not group_summary:
        return None

    df = pd.DataFrame(group_summary)

    fig = go.Figure()
    fig.add_bar(
        name="Baseline positive rate",
        x=df["group"].astype(str),
        y=df["baseline_positive_rate"]
    )
    fig.add_bar(
        name="Mitigated positive rate",
        x=df["group"].astype(str),
        y=df["mitigated_positive_rate"]
    )

    fig.update_layout(
        title="Positive Prediction Rate by Group",
        barmode="group",
        yaxis_title="Rate",
        margin=dict(l=20, r=20, t=50, b=20)
    )

    return fig.to_html(full_html=False,  include_plotlyjs="cdn")


def get_mitigation_audit_result(ds, prot_attr: str, mitigation_key: str):
    if mitigation_key == "lfr":
        return run_lfr_with_predictions(ds, prot_attr)
    elif mitigation_key == "gsr":
        return run_gsr_with_predictions(ds, prot_attr)
    elif mitigation_key == "roc":
        return run_roc_with_predictions(ds, prot_attr)
    else:
        raise ValueError(f"Unknown mitigation key: {mitigation_key}")


def prepare_surrogate_features(X_df: pd.DataFrame) -> pd.DataFrame:
    X = X_df.copy()
    if isinstance(X.index, pd.MultiIndex):
        X = X.reset_index()
    return X.reset_index(drop=True)


def fit_surrogate_for_mitigated_predictions(ds, prot_attr: str, mitigation_key: str):
    X_train, X_test, y_train, y_test = get_mitigation_split(ds, prot_attr)
    mitig = get_mitigation_audit_result(ds, prot_attr, mitigation_key)

    X_surrogate = prepare_surrogate_features(X_test)
    y_surrogate = mitig["audit_df"]["mitigated_pred"].astype(int).values #trained on the target mitigated predictions

    surrogate = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000))
    ])
    surrogate.fit(X_surrogate, y_surrogate)

    return surrogate, X_surrogate, mitig["audit_df"]


def run_shap_surrogate_explanation(
    ds,
    prot_attr: str,
    mitigation_key: str,
    top_k: int = 10,
    max_background: int = 100,
    max_eval: int = 200,
):
    surrogate, X_surrogate, audit_df = fit_surrogate_for_mitigated_predictions(
        ds, prot_attr, mitigation_key
    )


    # explain the chnaged predictions by mitigtion first 
    changed_idx = audit_df.index[audit_df["changed_by_mitigation"] == 1].tolist()
    if changed_idx:
        eval_idx = changed_idx[:max_eval]
    else:
        eval_idx = list(range(min(len(X_surrogate), max_eval)))

    X_eval = X_surrogate.iloc[eval_idx].copy()
    X_bg = X_surrogate.sample(min(max_background, len(X_surrogate)), random_state=42)

    def pred_fn(arr):
        
        arr_df = pd.DataFrame(arr, columns=X_surrogate.columns)
        return surrogate.predict_proba(arr_df)[:, 1]

    explainer = shap.Explainer(pred_fn, X_bg)
    shap_values = explainer(X_eval)

    vals = np.asarray(shap_values.values)
    if vals.ndim == 3:
        vals = vals[:, :, 1]

    mean_abs = pd.Series(
        np.abs(vals).mean(axis=0),
        index=X_surrogate.columns
    ).sort_values(ascending=False)


    # Global Shap feature importance plot
    top_global = mean_abs.head(top_k).sort_values(ascending=True)
    fig_global = px.bar(
        x=top_global.values,
        y=top_global.index,
        orientation="h",
        title="SHAP: Top Features Driving Mitigated Predictions"
    )

    #pick one strong case to explain locally ( large overall SHAP values across features )
    local_idx = int(np.argmax(np.abs(vals).sum(axis=1))) if len(vals) else 0
    local_series = pd.Series(vals[local_idx], index=X_surrogate.columns)
    local_series = local_series.reindex(local_series.abs().sort_values(ascending=False).index).head(top_k)
    local_plot = local_series.sort_values()

    fig_local = px.bar(
        x=local_plot.values,
        y=local_plot.index,
        orientation="h",
        title="SHAP: Local Explanation for One Changed Case"
    )

    return {
        "method": "shap",
        "n_explained_cases": int(len(X_eval)),
        "top_features": mean_abs.head(top_k).to_dict(),
        "global_chart": fig_global.to_html(full_html=False, include_plotlyjs=False),
        "local_chart": fig_local.to_html(full_html=False, include_plotlyjs=False),
        "row_index": int(eval_idx[local_idx]),
    }



def run_lime_surrogate_explanation(
    ds,
    prot_attr: str,
    mitigation_key: str,
    top_k: int = 8,
):
    surrogate, X_surrogate, audit_df = fit_surrogate_for_mitigated_predictions(
        ds, prot_attr, mitigation_key
    )

    changed_idx = audit_df.index[audit_df["changed_by_mitigation"] == 1].tolist()
    row_idx = changed_idx[0] if changed_idx else 0

    lime_explainer = LimeTabularExplainer(
        training_data=X_surrogate.values,
        feature_names=list(X_surrogate.columns),
        class_names=["Negative", "Positive"],
        mode="classification",
        discretize_continuous=True
    )

    exp = lime_explainer.explain_instance(
        X_surrogate.iloc[row_idx].values,
        surrogate.predict_proba,
        num_features=top_k
    )

    lime_df = pd.DataFrame(exp.as_list(), columns=["feature", "weight"]).sort_values("weight")

    fig_lime = px.bar(
        lime_df,
        x="weight",
        y="feature",
        orientation="h",
        title="LIME: Local Explanation for One Changed Case"
    )

    return {
        "method": "lime",
        "row_index": int(row_idx),
        "local_rules": exp.as_list(),
        "local_chart": fig_lime.to_html(full_html=False, include_plotlyjs=False),
    }


def build_case_explanation_from_index(ds, prot_attr, mitigation_key, row_idx):
    X_train, X_test, y_train, y_test = get_mitigation_split(ds, prot_attr)
    mitig = get_mitigation_audit_result(ds, prot_attr, mitigation_key)

    audit_df = mitig["audit_df"].reset_index(drop=True)

    row = audit_df.iloc[row_idx]

    b = int(row["baseline_pred"])
    m = int(row["mitigated_pred"])

    if b != m:
        return f"Prediction changed from {b} to {m}."
    else:
        return f"Prediction stayed the same at {b}."
    



    




def run_per_group_shap(
    ds,
    prot_attr: str,
    mitigation_key: str,
    top_k: int = 10,
    max_per_group: int = 200,
) -> dict:
    """
    To compute the global shap per group to check which which features the mitigated model relies on for each protected group
    """
    import plotly.graph_objects as go

    surrogate, X_surrogate, audit_df = fit_surrogate_for_mitigated_predictions(
        ds, prot_attr, mitigation_key
    )

    # background data for shap explain
    X_bg = X_surrogate.sample(min(100, len(X_surrogate)), random_state=42)

    def pred_fn(arr): #defone the prediction function for the surrogate model
        arr_df = pd.DataFrame(arr, columns=X_surrogate.columns)
        return surrogate.predict_proba(arr_df)[:, 1]

    explainer = shap.Explainer(pred_fn, X_bg)

    # prot_attr must be present in X_surrogate as a column
    if prot_attr not in X_surrogate.columns:
        from modules.explainability_causal_variants import prepare_numeric_df
        df_num = prepare_numeric_df(ds, prot_attr)
        prot_vals = df_num[prot_attr].values[: len(X_surrogate)]
        X_surrogate = X_surrogate.copy()
        X_surrogate[prot_attr] = prot_vals

    group_shap = {}
    for group_val in sorted(X_surrogate[prot_attr].unique()):
        mask = X_surrogate[prot_attr] == group_val
        X_group = X_surrogate[mask].head(max_per_group)
        if len(X_group) == 0:
            continue

        sv = explainer(X_group)
        v  = np.asarray(sv.values)
        if v.ndim == 3:
            v = v[:, :, 1]

        mean_abs = pd.Series(
            np.abs(v).mean(axis=0),
            index=X_surrogate.columns,
        ).sort_values(ascending=False).head(top_k)

        group_shap[str(int(group_val))] = mean_abs

    if len(group_shap) < 2:
        return {"error": "Not enough groups to compare.", "chart": None}

    # union of top features across all groups
    all_features = list(
        dict.fromkeys(
            feat
            for series in group_shap.values()
            for feat in series.index
        )
    )[:top_k]

    fig = go.Figure()
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]
    for i, (grp_label, series) in enumerate(group_shap.items()):
        vals = [float(series.get(f, 0.0)) for f in all_features]
        fig.add_bar(
            name=f"Group {grp_label}",
            x=all_features,
            y=vals,
            marker_color=colors[i % len(colors)],
        )

    fig.update_layout(
        barmode="group",
        title="Per-Group SHAP Feature Importance (privileged vs. unprivileged)",
        xaxis_title="Feature",
        yaxis_title="Mean |SHAP|",
        margin=dict(l=20, r=20, t=50, b=20),
    )

    #  not used 
    if len(group_shap) == 2:
        g0, g1 = list(group_shap.values())
        features_union = list(set(g0.index) | set(g1.index))
        divergence = float(
            sum(abs(g0.get(f, 0.0) - g1.get(f, 0.0)) for f in features_union)
        )
    else:
        divergence = None

    return {
        "chart":      fig.to_html(full_html=False, include_plotlyjs=False),
        "groups":     list(group_shap.keys()),
        "divergence": divergence,
    }


# ROC (Reject Option Classification)

def run_decision_boundary_shift(
    ds,
    prot_attr: str,
) -> dict:
 
    import plotly.graph_objects as go
    from sklearn.model_selection import train_test_split as _split
    from sklearn.metrics import balanced_accuracy_score as _bac

    X_train, X_test, y_train, y_test = get_mitigation_split(ds, prot_attr)

    X_fit, X_valid, y_fit, y_valid = _split(X_train, y_train, test_size=0.2, shuffle=False)

    baseline_lr = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(max_iter=2000)),
    ])
    baseline_lr.fit(X_fit, y_fit)

    score_valid = baseline_lr.predict_proba(X_valid)[:, 1]
    score_test  = baseline_lr.predict_proba(X_test)[:, 1]

    # replicate threshold sweep
    thresholds = np.linspace(0.01, 0.99, 100)
    ba_arr = np.array([
        _bac(y_valid, (score_valid >= t).astype(int))
        for t in thresholds
    ])
    best_thr = float(thresholds[np.argmax(ba_arr)])

    # recover group membership from MultiIndex
    X_test_plain = prepare_surrogate_features(X_test)
    if prot_attr not in X_test_plain.columns:
        prot_vals = X_test.index.get_level_values(prot_attr).values
        X_test_plain.insert(0, prot_attr, prot_vals)


    fig_dist = go.Figure()
    colors = ["#3498db", "#e74c3c"]
    for i, grp_val in enumerate(sorted(X_test_plain[prot_attr].unique())):
        mask = X_test_plain[prot_attr] == grp_val
        grp_scores = score_test[mask.values]
        fig_dist.add_trace(go.Histogram(
            x=grp_scores,
            name=f"Group {int(grp_val)}",
            opacity=0.6,
            nbinsx=40,
            marker_color=colors[i % len(colors)],
        ))

    fig_dist.add_vline(
        x=best_thr,
        line_dash="dash",
        line_color="black",
        annotation_text=f"Threshold = {best_thr:.3f}",
        annotation_position="top right",
    )
    fig_dist.update_layout(
        barmode="overlay",
        title="Score Distribution per Group with Decision Boundary",
        xaxis_title="Predicted score",
        yaxis_title="Count",
        margin=dict(l=20, r=20, t=50, b=20),
    )

    fig_sweep = go.Figure()
    fig_sweep.add_trace(go.Scatter(
        x=thresholds.tolist(),
        y=ba_arr.tolist(),
        mode="lines",
        name="Balanced accuracy",
        line_color="#2ecc71",
    ))
    fig_sweep.add_vline(
        x=best_thr,
        line_dash="dash",
        line_color="black",
        annotation_text=f"Best = {best_thr:.3f}",
        annotation_position="top right",
    )
    fig_sweep.update_layout(
        title="Threshold Sweep: Balanced Accuracy",
        xaxis_title="Threshold",
        yaxis_title="Balanced accuracy",
        margin=dict(l=20, r=20, t=50, b=20),
    )

    return {
        "best_threshold":  best_thr,
        "dist_chart":      fig_dist.to_html(full_html=False, include_plotlyjs=False),
        "sweep_chart":     fig_sweep.to_html(full_html=False, include_plotlyjs=False),
    }




def run_fairness_accuracy_tradeoff( #ROC PLOT, the tradeoff between fairness and accuracy
    ds,
    prot_attr: str,
) -> dict:
    """
    For the ROC threshold sweep, this plot every point change  as a curve, 
    SPD => on X axis, Accuracy => on Y axis.
    Also plots the single points for LFR and GSR so all three algorithms
    appear togather 
    """
    import plotly.graph_objects as go
    from sklearn.model_selection import train_test_split as _split
    from sklearn.metrics import accuracy_score as _acc

    X_train, X_test, y_train, y_test = get_mitigation_split(ds, prot_attr)
    X_fit, X_valid, y_fit, y_valid = _split(X_train, y_train, test_size=0.2, shuffle=False)

    baseline_lr = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(max_iter=2000)),
    ])
    baseline_lr.fit(X_fit, y_fit)
    score_test = baseline_lr.predict_proba(X_test)[:, 1]

    # sweep multiple thresholds to get the ROC curve 
    thresholds = np.linspace(0.01, 0.99, 80)
    roc_points = []
    for t in thresholds:
        y_hat = pd.Series(
            (score_test >= t).astype(int), index=y_test.index
        ).astype("int64")
        row = fairness_row(y_test, y_hat, prot_attr)
        spd = row.get("SP (stat parity diff)")
        acc = row.get("Accuracy")
        if spd is not None and acc is not None:
            roc_points.append({
                "threshold": float(t),
                "abs_spd": float(abs(spd)),
                "accuracy": float(acc),
            })

    roc_curve_df = pd.DataFrame(roc_points)

    # for the baseline point, use the default threshold of 0.5
    baseline_pred = pd.Series(
        (score_test >= 0.5).astype(int), index=y_test.index
    ).astype("int64")
    baseline_row = fairness_row(y_test, baseline_pred, prot_attr)

    # LFR and GSR 
    algorithm_points = []

    try:# try for LFR
        lfr_result = run_lfr_with_predictions(ds, prot_attr)
        lfr_row = lfr_result["summary"]
        algorithm_points.append({
            "label": "LFR (Pre-processing)",
            "abs_spd": float(abs(lfr_row.get("SP (stat parity diff)", 0))),
            "accuracy": float(lfr_row.get("Accuracy", 0)),
            "color": "#9b59b6",
        })
    except Exception:
        pass

    try: # Try for GSR
        gsr_result = run_gsr_with_predictions(ds, prot_attr)
        gsr_row = gsr_result["summary"]
        algorithm_points.append({
            "label": "GSR (In-processing)",
            "abs_spd": float(abs(gsr_row.get("SP (stat parity diff)", 0))),
            "accuracy": float(gsr_row.get("Accuracy", 0)),
            "color": "#e67e22",
        })
    except Exception:
        pass

    # Add the figure
    fig = go.Figure()

    # ROC sweep curve
    if not roc_curve_df.empty:
        fig.add_trace(go.Scatter(
            x=roc_curve_df["abs_spd"].tolist(),
            y=roc_curve_df["accuracy"].tolist(),
            mode="lines",
            name="ROC threshold sweep",
            line=dict(color="#3498db", width=2),
            hovertemplate="threshold=%{customdata:.3f}<br>|SPD|=%{x:.4f}<br>Acc=%{y:.4f}",
            customdata=roc_curve_df["threshold"].tolist(),
        ))

    # baseline point
    spd_b = baseline_row.get("SP (stat parity diff)")
    acc_b = baseline_row.get("Accuracy")
    if spd_b is not None and acc_b is not None:
        fig.add_trace(go.Scatter(
            x=[abs(float(spd_b))],
            y=[float(acc_b)],
            mode="markers+text",
            name="Baseline",
            marker=dict(color="#2c3e50", size=12, symbol="diamond"),
            text=["Baseline"],
            textposition="top center",
        ))

    # algorithm points
    for pt in algorithm_points:
        fig.add_trace(go.Scatter(
            x=[pt["abs_spd"]],
            y=[pt["accuracy"]],
            mode="markers+text",
            name=pt["label"],
            marker=dict(color=pt["color"], size=14, symbol="star"),
            text=[pt["label"]],
            textposition="top center",
        ))

    fig.update_layout(
        title="Fairness–Accuracy Tradeoff (lower |SPD| = fairer)",
        xaxis_title="|Statistical Parity Difference| (lower = fairer)",
        yaxis_title="Accuracy",
        margin=dict(l=20, r=20, t=50, b=20),
    )

    return {
        "chart":           fig.to_html(full_html=False, include_plotlyjs=False),
        "n_roc_points":    len(roc_points),
        "algorithm_points": algorithm_points,
    }