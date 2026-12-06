import sys, itertools
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from common import load, folds, save, TARGET
from fe import te_fold, make_keys

NAME = sys.argv[1] if len(sys.argv) > 1 else "lgb_te"
train, test, feats, cats = load()
y = train[TARGET].values
top = ["burnout_score", "engagement_score", "manager_support_score", "overtime_hours_per_week",
       "salary_hike_pct", "years_since_promotion", "work_life_balance_score", "job_role",
       "perceived_ai_job_risk", "work_mode"]
pairs = list(itertools.combinations(top, 2))
ktr_all = make_keys(train, feats, pairs)
kte = make_keys(test, feats, pairs)

params = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=31,
              min_child_samples=200, feature_fraction=0.5, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, n_jobs=16)

oof = np.zeros(len(train)); pred = np.zeros(len(test))
for k, (tr, va) in enumerate(folds(y)):
    ktr = {n: v[tr] for n, v in ktr_all.items()}
    kva = {n: v[va] for n, v in ktr_all.items()}
    te_tr, (te_va, te_te) = te_fold(ktr, y[tr], [kva, kte], m=20, seed=k)
    Xtr = pd.concat([train.iloc[tr][feats].reset_index(drop=True), te_tr], axis=1)
    Xva = pd.concat([train.iloc[va][feats].reset_index(drop=True), te_va], axis=1)
    Xte = pd.concat([test[feats].reset_index(drop=True), te_te], axis=1)
    m = lgb.train(params, lgb.Dataset(Xtr, y[tr], categorical_feature=cats), 10000,
                  valid_sets=[lgb.Dataset(Xva, y[va], categorical_feature=cats)],
                  callbacks=[lgb.early_stopping(300, verbose=False)])
    oof[va] = m.predict(Xva, num_iteration=m.best_iteration)
    pred += m.predict(Xte, num_iteration=m.best_iteration) / 5
    print(f"fold {k} auc {roc_auc_score(y[va], oof[va]):.5f} iters {m.best_iteration}", flush=True)
print(NAME, "CV AUC", round(roc_auc_score(y, oof), 6))
save(NAME, oof, pred, test["id"].values)
