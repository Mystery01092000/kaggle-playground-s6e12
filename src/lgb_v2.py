"""LightGBM experiment runner. Flags: te (nested target enc), of (orig-model features), orows (append orig rows to train folds)."""
import sys, itertools, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from common import load, folds, save, TARGET
from fe import te_fold, make_keys
from orig import orig_scores

flags = set(sys.argv[1:])
NAME = "lgb_" + ("_".join(sorted(flags)) or "plain")
lr_ = 0.02
train, test, feats, cats, orig, (rtr, rte) = load(with_orig=True, raw=True)
y = train[TARGET].values
X_all, X_te = train[feats].copy(), test[feats].copy()
X_or = orig[feats].copy()

if "of" in flags:
    a, b = orig_scores(rtr, rte, feats)
    ro = rtr.iloc[:0]  # orig rows get their own (in-sample) scores -> only used if orows; acceptable as small
    X_all = pd.concat([X_all.reset_index(drop=True), a], axis=1)
    X_te = pd.concat([X_te.reset_index(drop=True), b], axis=1)
    from orig import load_orig_raw
    oraw = load_orig_raw()
    c, _ = orig_scores(oraw, oraw.iloc[:1], feats)
    X_or = pd.concat([X_or.reset_index(drop=True), c], axis=1)

top = ["burnout_score", "engagement_score", "manager_support_score", "overtime_hours_per_week",
       "salary_hike_pct", "years_since_promotion", "work_life_balance_score", "job_role",
       "perceived_ai_job_risk", "work_mode"]
pairs = list(itertools.combinations(top, 2))
if "te" in flags:
    k_all, k_te = make_keys(train, feats, pairs), make_keys(test, feats, pairs)

params = dict(objective="binary", metric="auc", learning_rate=lr_, num_leaves=31,
              min_child_samples=200, feature_fraction=0.5, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, n_jobs=16)
t0 = time.time()
oof = np.zeros(len(train)); pred = np.zeros(len(test))
for k, (tr, va) in enumerate(folds(y)):
    Xtr, Xva, Xte, ytr = X_all.iloc[tr].reset_index(drop=True), X_all.iloc[va].reset_index(drop=True), X_te.reset_index(drop=True), y[tr]
    if "te" in flags:
        te_tr, (te_va, te_te) = te_fold({n: v[tr] for n, v in k_all.items()}, ytr,
                                        [{n: v[va] for n, v in k_all.items()}, k_te], m=20, seed=k)
        Xtr, Xva, Xte = [pd.concat([A, B], axis=1) for A, B in ((Xtr, te_tr), (Xva, te_va), (Xte, te_te))]
    if "orows" in flags and "te" not in flags:
        Xtr = pd.concat([Xtr, X_or], ignore_index=True); ytr = np.concatenate([ytr, orig[TARGET].values])
    m = lgb.train(params, lgb.Dataset(Xtr, ytr, categorical_feature=cats), 10000,
                  valid_sets=[lgb.Dataset(Xva, y[va], categorical_feature=cats)],
                  callbacks=[lgb.early_stopping(300, verbose=False)])
    oof[va] = m.predict(Xva, num_iteration=m.best_iteration)
    pred += m.predict(Xte, num_iteration=m.best_iteration) / 5
    print(f"fold {k} auc {roc_auc_score(y[va], oof[va]):.5f} iters {m.best_iteration}", flush=True)
print(NAME, "CV AUC", round(roc_auc_score(y, oof), 6), f"{time.time()-t0:.0f}s")
save(NAME, oof, pred, test["id"].values)
