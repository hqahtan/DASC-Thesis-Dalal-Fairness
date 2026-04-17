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
    before = fairness_row(y_test, baseline_pred, prot_attr)
    after = fairness_row(y_test, mitigated_pred, prot_attr)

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

    spd_before = fairness_comparison["before"].get("DP (stat parity diff)")
    spd_after = fairness_comparison["after"].get("DP (stat parity diff)")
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


    if explain_method == "logreg":
        explanation_result = run_causal_gap_seed_ensemble(
            ds=ds,
            sens_attr=prot_attr,
            chart_dir=chart_dir,
            threshold=threshold,
        )
    elif explain_method == "nn":
        explanation_result = run_causal_gap_neural_net(
            ds=ds,
            sens_attr=prot_attr,
            chart_dir=chart_dir,
            threshold=threshold,
        )
    elif explain_method == "feature":
        explanation_result = run_causal_gap_feature_strategy(
            ds=ds,
            sens_attr=prot_attr,
            chart_dir=chart_dir,
            threshold=threshold,
            feature_limit=feature_limit,
            sens_weight=sens_weight,
        )

    visuals = {}

    if explanation_result:
        visuals.update(build_explainability_visuals(explanation_result))

    group_chart = build_group_impact_chart(group_summary)
    if group_chart:
        visuals["group_impact"] = group_chart
    return {
        "fairness_comparison": fairness_comparison,
        "change_summary": change_summary,
        "group_summary": group_summary,
        "narrative": narrative,
        "audit_df_head": mitig["audit_df"].head(20).to_dict(orient="records"),
        "mitigation_debug": mitig.get("debug"),
        "explanation_result": explanation_result,
        "visuals": visuals,
    }



def build_explainability_visuals(exp: dict) -> dict:
    visuals = {}

    all_examples = pd.DataFrame(exp.get("all_examples", []))
    top_examples = pd.DataFrame(exp.get("top_examples", []))

    # Gap distribution histogram
    if not all_examples.empty and "causal_gap" in all_examples.columns:
        fig_gap = px.histogram(
            all_examples,
            x="causal_gap",
            nbins=40,
            title="Distribution of Causal Gaps"
        )
        fig_gap.update_layout(margin=dict(l=20, r=20, t=50, b=20))
        visuals["gap_hist"] = fig_gap.to_html(full_html=False, include_plotlyjs="cdn")

    #  Actual vs counterfactual scatter plott
    if not all_examples.empty and {"pred_actual", "pred_counterfactual"}.issubset(all_examples.columns):
        scatter_df = all_examples.sample(3000, random_state=42) if len(all_examples) > 3000 else all_examples

        fig_scatter = px.scatter(
            scatter_df,
            x="pred_actual",
            y="pred_counterfactual",
            color="label" if "label" in scatter_df.columns else None,
            title="Actual vs Counterfactual Predictions",
            hover_data=[c for c in ["causal_gap", "label", "pred_actual", "pred_counterfactual"] if c in scatter_df.columns],
            opacity=0.25
        )

        fig_scatter.add_shape(
            type="line",
            x0=0, y0=0, x1=1, y1=1, 
            line=dict(dash="dash")
        )
        fig_scatter.update_layout(margin=dict(l=20, r=20, t=50, b=20))
        visuals["scatter"] = fig_scatter.to_html(full_html=False, include_plotlyjs=False)

    # Label counts 
    label_counts = exp.get("label_counts", {})
    if label_counts:
        df_labels = pd.DataFrame({
            "label": list(label_counts.keys()),
            "count": list(label_counts.values())
        })
        fig_donut = px.pie(
            df_labels,
            names="label",
            values="count",
            hole=0.55,
            title="Explainability Label Distribution"
        )
        fig_donut.update_layout(margin=dict(l=20, r=20, t=50, b=20))
        visuals["label_donut"] = fig_donut.to_html(full_html=False, include_plotlyjs=False)

 

    return visuals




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

    return fig.to_html(full_html=False, include_plotlyjs=False)

