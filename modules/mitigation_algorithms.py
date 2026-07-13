

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn import metrics as skm
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aif360.sklearn.preprocessing import LearnedFairRepresentations
from aif360.sklearn.inprocessing import GridSearchReduction
from aif360.algorithms.preprocessing.reweighing import Reweighing
from aif360.algorithms.inprocessing.adversarial_debiasing import AdversarialDebiasing

from aif360.sklearn.metrics import (
    statistical_parity_difference,
    disparate_impact_ratio,
    equal_opportunity_difference,
    average_odds_difference,
)

from aif360.algorithms.postprocessing.reject_option_classification import RejectOptionClassification
from aif360.datasets import BinaryLabelDataset


def dataset_to_xy(ds):
    X = pd.DataFrame(ds.features, columns=list(ds.feature_names))
    y_raw = pd.Series(ds.labels.ravel(), name="label")
    fav = float(ds.favorable_label) if hasattr(ds, "favorable_label") else 1.0
    y = (y_raw.astype(float) == fav).astype("int64")

    prot = pd.DataFrame(
        ds.protected_attributes,
        columns=list(ds.protected_attribute_names)
    ).astype(int).reset_index(drop=True)

    X = X.reset_index(drop=True)

    ##
    X = X.drop(columns=[c for c in ds.protected_attribute_names if c in X.columns], errors="ignore")

    # protected attributes into the index, not in the data but into index 
    X.index = pd.MultiIndex.from_frame(prot)
    y.index = X.index

    return X, y


def to_binary_series(arr, favorable_label=1):
    
    s = pd.Series(arr).copy()


    ## favorable -> 1, everything else -> 0
    s = (s.astype(float) == float(favorable_label)).astype("int64")
    return s


def fairness_row(y_true, y_pred, prot_attr, favorable_label=1):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    from aif360.sklearn.metrics import (
        statistical_parity_difference,
        disparate_impact_ratio,
        equal_opportunity_difference,
        average_odds_difference,
        consistency_score,
    )

    y_true_bin = to_binary_series(y_true, favorable_label=favorable_label)
    y_pred_bin = to_binary_series(y_pred, favorable_label=favorable_label)

    # Consistency needs the feature matrix, extract from MultiIndex
    try:
        X_for_consistency = y_true_bin.index.to_frame(index=False)
        cons = float(consistency_score(X_for_consistency, y_pred_bin.values))
    except Exception:
        cons = None

    return {
        # fairness
        "SP (stat parity diff)":  statistical_parity_difference(
                                      y_true_bin, y_pred_bin, prot_attr=prot_attr),
        "DI (ratio)":             disparate_impact_ratio(
                                      y_true_bin, y_pred_bin, prot_attr=prot_attr),
        "EO (eq opp diff)":       equal_opportunity_difference(
                                      y_true_bin, y_pred_bin, prot_attr=prot_attr),
        "EOdds (avg odds diff)":  average_odds_difference(
                                      y_true_bin, y_pred_bin, prot_attr=prot_attr),
        "Consistency":            cons,
        # performance 
        "Accuracy":               accuracy_score(y_true_bin, y_pred_bin),
        "Balanced Accuracy":      balanced_accuracy_score(y_true_bin, y_pred_bin),
        "F1 Score":               f1_score(y_true_bin, y_pred_bin, zero_division=0),
    }


def to_bld_from_df(X_df, y_ser, prot_attr):
    
    df = X_df.copy()

    if isinstance(df.index, pd.MultiIndex) and prot_attr in df.index.names:
        df = df.reset_index()

    df["label"] = y_ser.values
    df = df.reset_index(drop=True)

    return BinaryLabelDataset(
        df=df,
        label_names=["label"],
        protected_attribute_names=[prot_attr],
        favorable_label=1,
        unfavorable_label=0
    )


# some helpers
def get_mitigation_split(ds, prot_attr: str):
    """
    test_size=0.3, shuffle=False
    """
    X, y = dataset_to_xy(ds)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, shuffle=False
    )
    return X_train, X_test, y_train, y_test


def run_baseline_for_mitigation(X_train, X_test, y_train, y_test):
    """
    baseline used for comparison with mitigation predictions.
    """
    baseline_lr = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(max_iter=2000))
    ])
    baseline_lr.fit(X_train, y_train)

    yhat_test = pd.Series(
        baseline_lr.predict(X_test),
        index=y_test.index,
        name="baseline_pred"
    ).astype("int64")

    score_test = baseline_lr.predict_proba(X_test)[:, 1]

    return {
        "model": baseline_lr,
        "y_pred": yhat_test,
        "scores": score_test
    }


# Miigation algorithms on splits
def run_lfr_on_split(X_train, X_test, y_train, y_test, prot_attr: str):
    def discrimination(y_true, y_pred):
        return abs(statistical_parity_difference(y_true, y_pred, prot_attr=prot_attr))

    #this for the combined score 
    def delta(y_true, y_pred, use_bal_acc=False):
        if use_bal_acc:
            return balanced_accuracy_score(y_true, y_pred) - discrimination(y_true, y_pred)
        return accuracy_score(y_true, y_pred) - discrimination(y_true, y_pred)

    max_delta = skm.make_scorer(delta, use_bal_acc=True)

    lfr = LearnedFairRepresentations(
        prot_attr,
        n_prototypes=25,
        max_iter=1000,
        random_state=1234
    )

    params = {
        "reconstruct_weight": [1e-2, 1e-3, 1e-4],
        "target_weight": [100, 1000],
        "fairness_weight": [0, 100, 1000],
    }

    grid = GridSearchCV(
        lfr,
        params,
        # scoring=max_delta, #was an epxperimentt
        cv=3,
        n_jobs=-1
    )
    grid.fit(X_train, y_train)

    best_lfr = grid.best_estimator_

    X_train_lfr = best_lfr.transform(X_train)
    X_test_lfr = best_lfr.transform(X_test)

    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_train_lfr, y_train)

    yhat = pd.Series(
        clf.predict(X_test_lfr),
        index=y_test.index,
        name=f"yhat_lfr_{prot_attr}"
    ).astype("int64")

    debug_info = prediction_debug_summary(y_test, yhat, label_name=f"LFR_{prot_attr}")

    # extra helpful details
    debug_info["best_params"] = grid.best_params_
    debug_info["train_size"] = int(len(y_train))
    debug_info["test_size"] = int(len(y_test))

    return {
        "y_pred": yhat,
        "summary": fairness_row(y_test, yhat, prot_attr),
        "debug": debug_info,
    }


def run_gsr_on_split(X_train, X_test, y_train, y_test, prot_attr: str):
    X_train_gsr = X_train.copy()
    X_test_gsr = X_test.copy()

    if isinstance(X_train_gsr.index, pd.MultiIndex) and prot_attr in X_train_gsr.index.names:
        X_train_gsr = X_train_gsr.reset_index()
    if isinstance(X_test_gsr.index, pd.MultiIndex) and prot_attr in X_test_gsr.index.names:
        X_test_gsr = X_test_gsr.reset_index()

    estimator = LogisticRegression(max_iter=2000)

    grid_search_red = GridSearchReduction(
        prot_attr=prot_attr,
        estimator=estimator,
        constraints="EqualizedOdds",
        grid_size=20,
        drop_prot_attr=False
    )

    grid_search_red.fit(X_train_gsr, y_train)

    gs_pred = pd.Series(
        grid_search_red.predict(X_test_gsr),
        index=y_test.index
    ).astype("int64")

    debug_info = prediction_debug_summary(y_test, gs_pred, label_name=f"GSR_{prot_attr}")
    debug_info["train_size"] = int(len(y_train))
    debug_info["test_size"] = int(len(y_test))

    return {
        "y_pred": gs_pred,
        "summary": fairness_row(y_test, gs_pred, prot_attr),
        "debug": debug_info,
    }


def run_roc_on_split(
    X_train,
    X_test,
    y_train,
    y_test,
    prot_attr: str,
    metric_name="Average odds difference",
    metric_lb=-0.05,
    metric_ub=0.05
):
    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X_train, y_train, test_size=0.2, shuffle=False
    )

    baseline_lr = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(max_iter=2000))
    ])

    baseline_lr.fit(X_fit, y_fit)

    score_valid = baseline_lr.predict_proba(X_valid)[:, 1]
    score_test = baseline_lr.predict_proba(X_test)[:, 1]

    bld_valid_true = to_bld_from_df(X_valid, y_valid, prot_attr)

    bld_valid_pred = bld_valid_true.copy(deepcopy=True)
    bld_valid_pred.scores = score_valid.reshape(-1, 1)

    yhat_valid = (score_valid >= 0.5).astype(int)
    bld_valid_pred.labels = yhat_valid.reshape(-1, 1)

    roc = RejectOptionClassification(
        unprivileged_groups=[{prot_attr: 0}],
        privileged_groups=[{prot_attr: 1}],
        low_class_thresh=0.01,
        high_class_thresh=0.99,
        num_class_thresh=100,
        num_ROC_margin=50,
        metric_name=metric_name,
        metric_lb=metric_lb,
        metric_ub=metric_ub
    )
    roc.fit(bld_valid_true, bld_valid_pred)

    bld_test_true = to_bld_from_df(X_test, y_test, prot_attr)

    bld_test_pred = bld_test_true.copy(deepcopy=True)
    bld_test_pred.scores = score_test.reshape(-1, 1)

    yhat_test = (score_test >= 0.5).astype(int)
    bld_test_pred.labels = yhat_test.reshape(-1, 1)

    bld_test_transf = roc.predict(bld_test_pred)
    yhat_roc_test = pd.Series(
        bld_test_transf.labels.ravel().astype(int),
        index=y_test.index
    )

    debug_info = prediction_debug_summary(y_test, yhat_roc_test, label_name=f"ROC_{prot_attr}")
    debug_info["train_size"] = int(len(y_train))
    debug_info["test_size"] = int(len(y_test))

    return {
        "y_pred": yhat_roc_test,
        "summary": fairness_row(y_test, yhat_roc_test, prot_attr),
        "debug": debug_info,
    }



def run_lfr_for_attr(ds, prot_attr: str):
    X, y = dataset_to_xy(ds)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, shuffle=False
    )
    return run_lfr_on_split(X_train, X_test, y_train, y_test, prot_attr)["summary"]


def run_gsr_for_attr(ds, prot_attr: str):
    X, y = dataset_to_xy(ds)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, shuffle=False
    )
    return run_gsr_on_split(X_train, X_test, y_train, y_test, prot_attr)["summary"]


def run_roc_for_attr(ds, prot_attr: str,
                     metric_name="Average odds difference",
                     metric_lb=-0.05, metric_ub=0.05):
    X, y = dataset_to_xy(ds)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, shuffle=False
    )
    return run_roc_on_split(
        X_train, X_test, y_train, y_test, prot_attr,
        metric_name=metric_name,
        metric_lb=metric_lb,
        metric_ub=metric_ub
    )["summary"]



# some APis

def run_selected_mitigations(ds, prot_attr: str, techniques: list[str]):
    results = {}

    if "lfr" in techniques:
        results["Pre: LFR"] = run_lfr_for_attr(ds, prot_attr)

    if "reweighing" in techniques:
        results["Pre: Reweighing"] = run_reweighing_for_attr(ds, prot_attr)["summary"]

    if "gsr" in techniques:
        results["In: GridSearchReduction"] = run_gsr_for_attr(ds, prot_attr)

    if "adversarial" in techniques:
            results["In: AdversarialDebiasing"] = run_adversarial_debiasing_for_attr(ds, prot_attr)["summary"]

    if "roc" in techniques:
        results["Post: RejectOptionClassification"] = run_roc_for_attr(ds, prot_attr)

    return results


def epsilon_check_from_result(row: dict, eps_threshold: float):
    spd = row.get("DP (stat parity diff)")
    if spd is None:
        return {"eps_hat": None, "eps_pass": False}

    eps_hat = abs(float(spd))
    return {
        "eps_hat": eps_hat,
        "eps_pass": eps_hat <= float(eps_threshold)
    }



def run_lfr_with_predictions(ds, prot_attr: str):
    X_train, X_test, y_train, y_test = get_mitigation_split(ds, prot_attr)

    baseline = run_baseline_for_mitigation(X_train, X_test, y_train, y_test)
    mitig = run_lfr_on_split(X_train, X_test, y_train, y_test, prot_attr)
    yhat = mitig["y_pred"]

    audit_df = pd.DataFrame({
        "row_id": np.arange(len(y_test)),
        "y_true": np.asarray(y_test).astype(int),
        "baseline_pred": np.asarray(baseline["y_pred"]).astype(int),
        "mitigated_pred": np.asarray(yhat).astype(int),
    })
    audit_df["changed_by_mitigation"] = (
        audit_df["baseline_pred"] != audit_df["mitigated_pred"]
    ).astype(int)

    return {
        "summary": mitig["summary"],
        "audit_df": audit_df,
        "debug": mitig.get("debug"),
    }


def run_gsr_with_predictions(ds, prot_attr: str):
    X_train, X_test, y_train, y_test = get_mitigation_split(ds, prot_attr)

    baseline = run_baseline_for_mitigation(X_train, X_test, y_train, y_test)
    mitig = run_gsr_on_split(X_train, X_test, y_train, y_test, prot_attr)
    gs_pred = mitig["y_pred"]

    audit_df = pd.DataFrame({
        "row_id": np.arange(len(y_test)),
        "y_true": np.asarray(y_test).astype(int),
        "baseline_pred": np.asarray(baseline["y_pred"]).astype(int),
        "mitigated_pred": np.asarray(gs_pred).astype(int),
    })
    audit_df["changed_by_mitigation"] = (
        audit_df["baseline_pred"] != audit_df["mitigated_pred"]
    ).astype(int)

    return {
        "summary": mitig["summary"],
        "audit_df": audit_df,
        "debug": mitig.get("debug"),
    }


def run_roc_with_predictions(ds, prot_attr: str,
                             metric_name="Average odds difference",
                             metric_lb=-0.05, metric_ub=0.05):
    X_train, X_test, y_train, y_test = get_mitigation_split(ds, prot_attr)


    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X_train, y_train, test_size=0.2, shuffle=False
    )

    baseline_lr = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(max_iter=2000))
    ])
    baseline_lr.fit(X_fit, y_fit)

    score_test = baseline_lr.predict_proba(X_test)[:, 1]

    num_thresh = 100
    class_thresh_arr = np.linspace(0.01, 0.99, num_thresh)
    ba_arr = np.zeros(num_thresh)

    score_valid = baseline_lr.predict_proba(X_valid)[:, 1]
    for i, thr in enumerate(class_thresh_arr):
        pred_valid = (score_valid >= thr).astype(int)
        ba_arr[i] = balanced_accuracy_score(y_valid, pred_valid)

    best_thr = class_thresh_arr[np.argmax(ba_arr)]

    baseline_test_pred = pd.Series(
        (score_test >= best_thr).astype(int),
        index=y_test.index
    ).astype("int64")

    mitig = run_roc_on_split(
        X_train, X_test, y_train, y_test, prot_attr,
        metric_name=metric_name,
        metric_lb=metric_lb,
        metric_ub=metric_ub
    )
    yhat_roc_test = mitig["y_pred"]

    audit_df = pd.DataFrame({
        "row_id": np.arange(len(y_test)),
        "y_true": np.asarray(y_test).astype(int),
        "baseline_pred": np.asarray(baseline_test_pred).astype(int),
        "mitigated_pred": np.asarray(yhat_roc_test).astype(int),
    })
    audit_df["changed_by_mitigation"] = (
        audit_df["baseline_pred"] != audit_df["mitigated_pred"]
    ).astype(int)

    return {
        "summary": mitig["summary"],
        "audit_df": audit_df,
        "debug": mitig.get("debug"),
    }


def run_reweighing_for_attr(ds, prot_attr: str):
  
    X, y = dataset_to_xy(ds)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, shuffle=False
    )

   
    df_train = X_train.copy()
    if isinstance(df_train.index, pd.MultiIndex):
        df_train = df_train.reset_index()
    df_train["label"] = np.asarray(y_train)

    bld_train = BinaryLabelDataset(
        df=df_train,
        label_names=["label"],
        protected_attribute_names=[prot_attr],
        favorable_label=1,
        unfavorable_label=0,
    )

    priv_val   = float(df_train[prot_attr].max())
    unpriv_val = float(df_train[prot_attr].min())

    RW = Reweighing(
        unprivileged_groups=[{prot_attr: unpriv_val}],
        privileged_groups=[{prot_attr: priv_val}],
    )
    RW.fit(bld_train)
    bld_train_rw = RW.transform(bld_train)
    instance_weights = bld_train_rw.instance_weights.ravel()

    # Train weighted LogisticRegression on top
    X_tr = X_train.copy()
    if isinstance(X_tr.index, pd.MultiIndex):
        X_tr = X_tr.reset_index()

    X_te = X_test.copy()
    if isinstance(X_te.index, pd.MultiIndex):
        X_te = X_te.reset_index()

    clf = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr",     LogisticRegression(max_iter=2000)),
    ])
    clf.fit(X_tr, y_train, lr__sample_weight=instance_weights)

    yhat = pd.Series(
        clf.predict(X_te), index=y_test.index
    ).astype("int64")

    debug_info = prediction_debug_summary(yhat, yhat, label_name=f"Reweighing_{prot_attr}")
    debug_info["train_size"] = int(len(y_train))
    debug_info["test_size"]  = int(len(y_test))

    return {
        "y_pred":  yhat,
        "summary": fairness_row(y_test, yhat, prot_attr),
        "debug":   debug_info,
    }


def run_adversarial_debiasing_for_attr(ds, prot_attr: str,
                                        num_epochs: int = 50,
                                        batch_size: int = 128):

    import tensorflow as tf
    tf.compat.v1.disable_eager_execution()
    X, y = dataset_to_xy(ds)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, shuffle=False
    )

    def to_bld(X_split, y_split):
        df = X_split.copy()
        if isinstance(df.index, pd.MultiIndex):
            df = df.reset_index()
        df["label"] = np.asarray(y_split)
        return BinaryLabelDataset(
            df=df,
            label_names=["label"],
            protected_attribute_names=[prot_attr],
            favorable_label=1,
            unfavorable_label=0,
        )

    bld_train = to_bld(X_train, y_train)
    bld_test  = to_bld(X_test,  y_test)

    prot_idx   = list(bld_train.protected_attribute_names).index(prot_attr)
    priv_val   = float(bld_train.protected_attributes[:, prot_idx].max())
    unpriv_val = float(bld_train.protected_attributes[:, prot_idx].min())

    tf.compat.v1.reset_default_graph()
    sess = tf.compat.v1.Session()

    adv_deb = AdversarialDebiasing(
        privileged_groups=[{prot_attr: priv_val}],
        unprivileged_groups=[{prot_attr: unpriv_val}],
        scope_name=f"adv_deb_{prot_attr}",
        debias=True,
        sess=sess,
        num_epochs=num_epochs,
        batch_size=batch_size,
    )

    adv_deb.fit(bld_train)
    bld_pred = adv_deb.predict(bld_test)
    sess.close()

    yhat = pd.Series(
        bld_pred.labels.ravel().astype(int),
        index=y_test.index,
    )

    debug_info = prediction_debug_summary(yhat, yhat, label_name=f"AdvDeb_{prot_attr}")
    debug_info["train_size"] = int(len(y_train))
    debug_info["test_size"]  = int(len(y_test))

    return {
        "y_pred":  yhat,
        "summary": fairness_row(y_test, yhat, prot_attr),
        "debug":   debug_info,
    }



def prediction_debug_summary(y_true, y_pred, label_name: str = "prediction"):

    # debuge some issues in the mitigation predictions
    y_true_arr = np.asarray(y_true).astype(int)
    y_pred_arr = np.asarray(y_pred).astype(int)

    pred_counts = pd.Series(y_pred_arr).value_counts(dropna=False).sort_index().to_dict()
    true_counts = pd.Series(y_true_arr).value_counts(dropna=False).sort_index().to_dict()

    positive_rate = float(np.mean(y_pred_arr == 1))
    matches = int(np.sum(y_true_arr == y_pred_arr))
    total = int(len(y_true_arr))

    return {
        "label_name": label_name,
        "unique_predictions": sorted(pd.unique(y_pred_arr).tolist()),
        "prediction_counts": pred_counts,
        "true_label_counts": true_counts,
        "positive_prediction_rate": positive_rate,
        "n_correct": matches,
        "n_total": total,
        "accuracy": float(matches / total) if total > 0 else None,
        "collapsed_constant_prediction": bool(len(pd.unique(y_pred_arr)) == 1),
    }