"""LightGBM with numeric features duplicated as native categoricals (+ frequency counts)."""
import sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from common import load, folds, save, TARGET

NAME = "lgb_cat"
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
train, test, feats, cats = load()
y = train[TARGET].values
full = pd.concat([train[feats], test[feats]], ignore_index=True)
newcats = list(cats)
for f in feats:
    if f in cats:
        continue
    codes, _ = pd.factorize(full[f])
    if full[f].nunique() <= 400:
        full[f + "_c"] = codes.astype("int32"); newcats.append(f + "_c")
    full[f + "_cnt"] = full[f].map(full[f].value_counts()).astype("int32")
X_all, X_te = full.iloc[:len(train)].reset_index(drop=True), full.iloc[len(train):].reset_index(drop=True)

params = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=31,
              min_child_samples=200, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=10.0, cat_smooth=50, cat_l2=10, max_cat_to_onehot=8, min_data_per_group=200,
              verbose=-1, n_jobs=16, seed=SEED)
t0 = time.time()
oof = np.zeros(len(train)); pred = np.zeros(len(test))
for k, (tr, va) in enumerate(folds(y)):
    m = lgb.train(params, lgb.Dataset(X_all.iloc[tr], y[tr], categorical_feature=newcats), 10000,
                  valid_sets=[lgb.Dataset(X_all.iloc[va], y[va], categorical_feature=newcats)],
                  callbacks=[lgb.early_stopping(300, verbose=False)])
    oof[va] = m.predict(X_all.iloc[va], num_iteration=m.best_iteration)
    pred += m.predict(X_te, num_iteration=m.best_iteration) / 5
    print(f"fold {k} auc {roc_auc_score(y[va], oof[va]):.5f} iters {m.best_iteration}", flush=True)
print(NAME, "CV AUC", round(roc_auc_score(y, oof), 6), f"{time.time()-t0:.0f}s")
save(f"{NAME}_s{SEED}", oof, pred, test["id"].values)
