import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aif360.sklearn.preprocessing import LearnedFairRepresentations
from aif360.sklearn.inprocessing import GridSearchReduction
from aif360.algorithms.preprocessing.reweighing import Reweighing
from aif360.algorithms.inprocessing.adversarial_debiasing import AdversarialDebiasing
from aif360.datasets import BinaryLabelDataset

from modules.explainability_causal_variants import (
    prepare_numeric_df,
    choose_flip_values,
    fit_logreg_pipeline,
    fit_mlp_pipeline,
    compute_counterfactual_gaps_for_model,
    label_from_gap,
    select_top_features,
)
from modules.mitigation_algorithms import (
    dataset_to_xy,
    fairness_row,
)



def gaps_to_weights(gaps: np.ndarray, strategy: str = "linear",
                    k: float = 5.0, min_weight: float = 0.1) -> np.ndarray:

    gaps = np.asarray(gaps, dtype=float)

    # scalling strategy
    if strategy == "linear":
        weights = gaps.copy()
    elif strategy == "sqrt":
        weights = np.sqrt(gaps)
    elif strategy == "exponential":
        weights = np.exp(k * gaps)


    # normalise to [min_weight, 1] range
    w_min, w_max = weights.min(), weights.max()
    if w_max > w_min: #not identical w
        weights = min_weight + (1.0 - min_weight) * (weights - w_min) / (w_max - w_min)
    else:
        weights = np.ones_like(weights)

    return weights



def get_train_causal_gaps( # it only get the gaps and labels for the training set, not the test set
    X_train,
    y_train,
    ds,
    prot_attr:     str,
    method:        str   = "logreg",
    threshold:     float = 0.05,
    seed:          int   = 42,
    feature_limit: int   = 12,
    sens_weight:   float = 1.0,
) -> pd.DataFrame:


## per row causal gap computation on training set

    df_full = prepare_numeric_df(ds, prot_attr)
    low_val, high_val = choose_flip_values(df_full, prot_attr) # all are binanry but the the flip is both ways.

    X_tr = X_train.copy()
    if isinstance(X_tr.index, pd.MultiIndex):
        X_tr = X_tr.reset_index()

    X_tr = X_tr.select_dtypes(include=[np.number]).copy()
    X_tr = X_tr.drop(columns=["_label"], errors="ignore")
    y_tr = np.asarray(y_train).astype(int)

    if method == "logreg":
        model = fit_logreg_pipeline(random_state=seed)
        model.fit(X_tr, y_tr)
        _, _, gaps = compute_counterfactual_gaps_for_model(
            model, X_tr, prot_attr, low_val, high_val
        )

    elif method == "nn":
        model = fit_mlp_pipeline(random_state=seed)
        model.fit(X_tr, y_tr)
        _, _, gaps = compute_counterfactual_gaps_for_model(
            model, X_tr, prot_attr, low_val, high_val
        )

    elif method == "feature":
        selected_cols = select_top_features(X_tr, y_tr, prot_attr, top_k=feature_limit)
        X_tr_sel = X_tr[selected_cols].copy()


        lv = low_val  * sens_weight if sens_weight != 1.0 else low_val
        hv = high_val * sens_weight if sens_weight != 1.0 else high_val
        if sens_weight != 1.0:
            X_tr_sel[prot_attr] = X_tr_sel[prot_attr] * sens_weight
        model = fit_logreg_pipeline(random_state=seed)
        model.fit(X_tr_sel, y_tr)
        _, _, gaps = compute_counterfactual_gaps_for_model(
            model, X_tr_sel, prot_attr, lv, hv
        )

    else:
        raise ValueError(f"Unknown method: {method}")

    labels = [label_from_gap(g, threshold) for g in gaps]

    return pd.DataFrame({
        "row_id":               np.arange(len(y_tr)),
        "causal_gap":           gaps,
        "explainability_label": labels,
    })




# below are the individual mitigation method runners, no use of GridSearchCV 

def _lfr_run(X_train, X_test, y_train, y_test, prot_attr,
             sample_weights=None):

    lfr = LearnedFairRepresentations(
        prot_attr,
        n_prototypes=25,
        max_iter=5000,
        random_state=1234,
        reconstruct_weight=1e-3,
        target_weight=1000,
        fairness_weight=100,
    )
    lfr.fit(X_train, y_train)

    X_tr_lfr = lfr.transform(X_train)
    X_te_lfr = lfr.transform(X_test)

    clf = LogisticRegression(max_iter=2000)
    if sample_weights is not None:
        clf.fit(X_tr_lfr, y_train, sample_weight=sample_weights)
    else:
        clf.fit(X_tr_lfr, y_train)

    yhat = pd.Series(
        clf.predict(X_te_lfr), index=y_test.index
    ).astype("int64")
    return {"y_pred": yhat, "summary": fairness_row(y_test, yhat, prot_attr)}


def _gsr_run(X_train, X_test, y_train, y_test, prot_attr,
             sample_weights=None):
 
    X_tr = X_train.copy()
    y_tr = y_train.copy()

    if isinstance(X_tr.index, pd.MultiIndex) and prot_attr in X_tr.index.names:
        X_tr = X_tr.reset_index()

    X_te = X_test.copy()
    if isinstance(X_te.index, pd.MultiIndex) and prot_attr in X_te.index.names:
        X_te = X_te.reset_index()

    if sample_weights is not None: # GSR doesn't take sample weights directly, so we do weighted resampling before fitting

        #the duplication counted based on the weights
        weights = np.asarray(sample_weights)
        min_w   = weights.min() 
        repeat_counts = np.maximum(1, np.round(weights / min_w).astype(int)) # make sure it is reapted at least one
        indices = np.repeat(np.arange(len(X_tr)), repeat_counts) # asign repated conunt for each incecs 

        X_tr = X_tr.iloc[indices].reset_index(drop=True)
        y_tr = pd.Series(
            np.asarray(y_tr)[indices],
            name=getattr(y_tr, "name", "label")
        ).reset_index(drop=True)

    gsr = GridSearchReduction(
        prot_attr=prot_attr,
        estimator=LogisticRegression(max_iter=2000),
        constraints="EqualizedOdds",
        grid_size=10,   
        drop_prot_attr=False,
    )
    gsr.fit(X_tr, y_tr)

    yhat = pd.Series(
        gsr.predict(X_te), index=y_test.index
    ).astype("int64")
    return {"y_pred": yhat, "summary": fairness_row(y_test, yhat, prot_attr)}


def _reweighing_run(X_train, X_test, y_train, y_test, prot_attr,
                    sample_weights=None):
   
    # Build BinaryLabelDataset for Reweighing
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
    bld_rw = RW.transform(bld_train)
    rw_weights = bld_rw.instance_weights.ravel()

    # Combine Reweighing weights with causal gap weights
    if sample_weights is not None:
        combined_weights = rw_weights * np.asarray(sample_weights)
    else:
        combined_weights = rw_weights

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
    clf.fit(X_tr, y_train, lr__sample_weight=combined_weights)

    yhat = pd.Series(
        clf.predict(X_te), index=y_test.index
    ).astype("int64")
    return {"y_pred": yhat, "summary": fairness_row(y_test, yhat, prot_attr)}


def _adversarial_run(X_train, X_test, y_train, y_test, prot_attr,
                     sample_weights=None, num_epochs=50, batch_size=128):
    
    import tensorflow as tf
    tf.compat.v1.disable_eager_execution()
    tf.compat.v1.reset_default_graph()

    X_tr = X_train.copy()
    y_tr = y_train.copy()

    # Weighted resampling before adversarial training
    if sample_weights is not None:
        if isinstance(X_tr.index, pd.MultiIndex):
            X_tr = X_tr.reset_index()
        weights = np.asarray(sample_weights)
        min_w   = weights.min()
        repeat_counts = np.maximum(1, np.round(weights / min_w).astype(int))
        indices = np.repeat(np.arange(len(X_tr)), repeat_counts)
        X_tr = X_tr.iloc[indices].reset_index(drop=True)
        y_tr = pd.Series(
            np.asarray(y_tr)[indices],
            name=getattr(y_tr, "name", "label")
        ).reset_index(drop=True)
    else:
        if isinstance(X_tr.index, pd.MultiIndex):
            X_tr = X_tr.reset_index()

    X_te = X_test.copy()
    if isinstance(X_te.index, pd.MultiIndex):
        X_te = X_te.reset_index()

    def to_bld(X_s, y_s):
        
        df = X_s.copy()
        df["label"] = np.asarray(y_s)
        return BinaryLabelDataset(
            df=df,
            label_names=["label"],
            protected_attribute_names=[prot_attr],
            favorable_label=1,
            unfavorable_label=0,
        )

    bld_train = to_bld(X_tr, y_tr)
    bld_test  = to_bld(X_te, y_test)

    prot_idx   = list(bld_train.protected_attribute_names).index(prot_attr)
    priv_val   = float(bld_train.protected_attributes[:, prot_idx].max())
    unpriv_val = float(bld_train.protected_attributes[:, prot_idx].min())

    sess = tf.compat.v1.Session()
    adv_deb = AdversarialDebiasing(
        privileged_groups=[{prot_attr: priv_val}],
        unprivileged_groups=[{prot_attr: unpriv_val}],
        scope_name=f"adv_deb_adaptive_{prot_attr}",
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
    return {"y_pred": yhat, "summary": fairness_row(y_test, yhat, prot_attr)}




def run_adaptive_weighted_comparison( # The main algorithm that runs the adaptive weighted comparison for all mitigation methods
    ds,
    prot_attr:      str,
    method:         str   = "logreg",
    threshold:      float = 0.05,
    seed:           int   = 42,
    feature_limit:  int   = 12,
    sens_weight:    float = 1.0,
    scale_strategy: str   = "linear",   # linear | sqrt | exponential
    exp_k:          float = 5.0,
    min_weight:     float = 0.1,
    test_size:      float = 0.3,
) -> dict:

    # Split
    X, y = dataset_to_xy(ds)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )

    # Causal gaps on training set
    gap_df = get_train_causal_gaps(
        X_train=X_train,
        y_train=y_train,
        prot_attr=prot_attr,
        ds=ds,
        method=method,
        threshold=threshold,
        seed=seed,
        feature_limit=feature_limit,
        sens_weight=sens_weight,
    )
    gaps          = np.array(gap_df["causal_gap"].values)
    sample_weights = gaps_to_weights(gaps, strategy=scale_strategy,
                                     k=exp_k, min_weight=min_weight) # scalling applied  
    
    label_counts  = gap_df["explainability_label"].value_counts().to_dict()


    gap_stats = {
        "mean":   float(np.mean(gaps)),
        "median": float(np.median(gaps)),
        "max":    float(np.max(gaps)),
        "pct_above_threshold": float(np.mean(gaps >= threshold)),
        "weight_min":  float(sample_weights.min()),
        "weight_max":  float(sample_weights.max()),
        "weight_mean": float(sample_weights.mean()),
    }

    # Baseline
    baseline_pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr",     LogisticRegression(max_iter=2000)),
    ])
    baseline_pipe.fit(X_train, y_train)
    baseline_pred = pd.Series(
        baseline_pipe.predict(X_test), index=y_test.index
    ).astype("int64")
    baseline_summary = fairness_row(y_test, baseline_pred, prot_attr)

    # 4. All eight mitigation variants (standard + adaptive for each method)
    lfr_std  = _lfr_run(X_train, X_test, y_train, y_test, prot_attr)
    lfr_wtd  = _lfr_run(X_train, X_test, y_train, y_test, prot_attr, sample_weights)
    gsr_std  = _gsr_run(X_train, X_test, y_train, y_test, prot_attr)
    gsr_wtd  = _gsr_run(X_train, X_test, y_train, y_test, prot_attr, sample_weights)
    rw_std   = _reweighing_run(X_train, X_test, y_train, y_test, prot_attr)
    rw_wtd   = _reweighing_run(X_train, X_test, y_train, y_test, prot_attr, sample_weights)
    adv_std  = _adversarial_run(X_train, X_test, y_train, y_test, prot_attr)
    adv_wtd  = _adversarial_run(X_train, X_test, y_train, y_test, prot_attr, sample_weights)
    
 
    def _fmt(s):  # formatting
        return {k: float(v) if isinstance(v, (float, np.floating)) else v
                for k, v in s.items()}

    results = {
        "Baseline (no mitigation)":              _fmt(baseline_summary),
        "LFR : Standard":                        _fmt(lfr_std["summary"]),
        "LFR : Adaptive-Weighted":               _fmt(lfr_wtd["summary"]),
        "GSR : Standard":                        _fmt(gsr_std["summary"]),
        "GSR : Adaptive-Weighted":               _fmt(gsr_wtd["summary"]),
        "Reweighing : Standard":                 _fmt(rw_std["summary"]),
        "Reweighing : Adaptive-Weighted":        _fmt(rw_wtd["summary"]),
        "AdversarialDebiasing : Standard":       _fmt(adv_std["summary"]),
        "AdversarialDebiasing : Adaptive-Weighted": _fmt(adv_wtd["summary"]),
    }

    # Deltas
    metrics = ["SP (stat parity diff)", "DI (ratio)", "EO (eq opp diff)",
               "EOdds (avg odds diff)", "Consistency",
               "Accuracy", "Balanced Accuracy", "F1 Score"]

    def _delta(guided_key, std_key):
        deltas = {}
        higher_is_better = ["DI (ratio)", "Consistency",
                             "Accuracy", "Balanced Accuracy", "F1 Score"]
        for m in metrics:
            g_val = results[guided_key].get(m)
            s_val = results[std_key].get(m)
            if g_val is None or s_val is None:
                deltas[m] = None
            elif m in higher_is_better:
                deltas[m] = g_val - s_val
            else:
                deltas[m] = abs(s_val) - abs(g_val) # to see the improvement in fairness metrics, we take the absolute difference and subtract guided from standard
        return deltas

    delta_rows = [ # caculated per variants, the difference between the adaptive and standard mitigation methods
        {"label": "LFR Adaptive vs Standard",
         "deltas": _delta("LFR : Adaptive-Weighted", "LFR : Standard")},
        {"label": "GSR Adaptive vs Standard",
         "deltas": _delta("GSR : Adaptive-Weighted", "GSR : Standard")},
        {"label": "Reweighing Adaptive vs Standard",
         "deltas": _delta("Reweighing : Adaptive-Weighted", "Reweighing : Standard")},
        {"label": "AdversarialDebiasing Adaptive vs Standard",
         "deltas": _delta("AdversarialDebiasing : Adaptive-Weighted", "AdversarialDebiasing : Standard")},
    ]


    best_di  = max(r["DI (ratio)"]        for r in results.values())
    best_acc = max(r["Accuracy"]           for r in results.values())
    best_bal = max(r["Balanced Accuracy"]  for r in results.values())
    best_f1  = max(r["F1 Score"]           for r in results.values())
    best_con = max((r["Consistency"] for r in results.values()
                    if r.get("Consistency") is not None), default=None)
    best_fairness = {
        m: min(abs(r[m]) for r in results.values())
        for m in ["SP (stat parity diff)", "EO (eq opp diff)", "EOdds (avg odds diff)"]
    }


    return {
        "prot_attr":      prot_attr,
        "method":         method,
        "scale_strategy": scale_strategy,
        "threshold":      threshold,
        "train_label_counts": label_counts,
        "gap_stats":      gap_stats,
        "results":        results,
        "delta_rows":     delta_rows,
       "best_di":        best_di,
        "best_acc":       best_acc,
        "best_bal":       best_bal,
        "best_f1":        best_f1,
        "best_con":       best_con,
        "best_fairness":  best_fairness,
     

    }



