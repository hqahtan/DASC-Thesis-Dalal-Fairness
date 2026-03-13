import pandas as pd
from typing import Dict, List
from aif360.metrics import BinaryLabelDatasetMetric


def get_attr_values(df: pd.DataFrame, attr: str) -> List[float]:
    vals = sorted(pd.unique(df[attr].dropna()))
    return [float(v) for v in vals]


def build_intersection_groups(df: pd.DataFrame, sens_attrs: List[str]) -> List[Dict[str, float]]:
    # all combinations
    combos = df[sens_attrs].drop_duplicates().to_dict(orient="records")
    return [{k: float(v) for k, v in row.items()} for row in combos]


def group_label(group_dict: Dict[str, float]) -> str:
    #for dispaly
    return ", ".join([f"{k}={v}" for k, v in group_dict.items()])


def compute_intersection_base_rates(ds, df: pd.DataFrame, sens_attrs: List[str]) -> List[Dict]:
    """
    Compute base rate manually for every observed intersectional group.
    """
    all_groups = build_intersection_groups(df, sens_attrs)
    favorable = float(getattr(ds, "favorable_label", 1.0))

    rows = []

    for g in all_groups:
        mask = pd.Series(True, index=df.index)
        for attr, val in g.items():
            mask = mask & (df[attr] == val)

        group_df = df[mask]

        if len(group_df) == 0:
            continue

        br = float((group_df["_label"] == favorable).mean())

        rows.append({
            "group": g,
            "group_label": group_label(g),
            "base_rate": br,
        })

    return sorted(rows, key=lambda x: x["base_rate"])

def choose_mitigation(spd: float, di: float) -> str:
    if abs(spd) > 0.10 or di < 0.80: # more severe, needs stronger mitigation from data level
        return "Reweighing or LFR"
    if abs(spd) > 0.05 or di < 0.90: 
        return "GridSearchReduction" # less severe, can try post-processing
    return "RejectOptionClassification"


def compute_fairness_summary_intersectional(ds, df: pd.DataFrame, sens_attrs: List[str]) -> Dict:
 # Compute intersectional fairness summary for 2 sensitive attributes.


    
    group_rows = compute_intersection_base_rates(ds, df, sens_attrs)

    disadvantaged = group_rows[0]
    privileged = group_rows[-1] # lowest and highest base rates

    disadvantaged_group = disadvantaged["group"]
    privileged_group = privileged["group"]

    m = BinaryLabelDatasetMetric(
        ds,
        unprivileged_groups=[disadvantaged_group],
        privileged_groups=[privileged_group]
    )

    spd = float(m.statistical_parity_difference())
    di = float(m.disparate_impact())
    base_unpriv = float(m.base_rate(privileged=False))
    base_priv = float(m.base_rate(privileged=True))

    if abs(spd) >= abs(1 - di):
        main_metric = "Statistical Parity Difference"
        main_value = spd
    else:
        main_metric = "Disparate Impact"
        main_value = di

    recommendation = choose_mitigation(spd=spd, di=di)

    return {
        "sens_attrs": sens_attrs,
        "all_group_rates": group_rows,
        "disadvantaged_group": disadvantaged["group_label"],
        "privileged_group": privileged["group_label"],
        "base_rate_unpriv": base_unpriv,
        "base_rate_priv": base_priv,
        "stat_parity": spd,
        "disparate_impact": di,
        "main_metric": main_metric,
        "main_value": main_value,
        "recommendation": recommendation,
    }