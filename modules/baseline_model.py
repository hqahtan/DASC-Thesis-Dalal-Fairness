import pandas as pd
from typing import Dict, List

from aif360.metrics import ClassificationMetric
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def get_attr_values(df: pd.DataFrame, attr: str) -> List[float]:
    vals = sorted(pd.unique(df[attr].dropna()))
    return [float(v) for v in vals]


def build_groups(df: pd.DataFrame, sens_attr: str, priv_value: float):
    #seprate the groups 
    values = get_attr_values(df, sens_attr)
    unpriv_values = [v for v in values if v != priv_value]
    unprivileged_groups = [{sens_attr: v} for v in unpriv_values]
    privileged_groups = [{sens_attr: priv_value}]
    return unprivileged_groups, privileged_groups


def train_baseline_and_predict(ds, split_ratio: float = 0.7, seed: int = 42):
    
    train_ds, test_ds = ds.split([split_ratio], shuffle=True, seed=seed)

    X_train = train_ds.features
    y_train = train_ds.labels.ravel()

    X_test = test_ds.features
    y_test = test_ds.labels.ravel()

    clf = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("lr", LogisticRegression(max_iter=2000)),
    ])
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    pred_ds = test_ds.copy(deepcopy=True)
    pred_ds.labels = y_pred.reshape(-1, 1)

    accuracy = float((y_pred == y_test).mean())
    return train_ds, test_ds, pred_ds, accuracy


def compute_model_fairness_metrics(
    test_ds,
    pred_ds,
    df_test: pd.DataFrame,
    sens_attr: str,
    priv_value: float,
    selected_metric_keys: List[str],
) -> Dict[str, float]:

    unprivileged_groups, privileged_groups = build_groups(df_test, sens_attr, priv_value)

    cm = ClassificationMetric(
        test_ds,
        pred_ds,
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups
    )

    out: Dict[str, float] = {}

    for key in selected_metric_keys:
        if key == "tpr_diff":
            out[key] = float(cm.true_positive_rate_difference())
        elif key == "fpr_diff":
            out[key] = float(cm.false_positive_rate_difference())
        elif key == "eod":
            out[key] = float(cm.equalized_odds_difference())
        elif key == "avg_odds":
            out[key] = float(cm.average_odds_difference())

    return out