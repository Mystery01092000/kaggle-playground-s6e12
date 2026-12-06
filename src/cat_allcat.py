import sys
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from common import load, folds, save, TARGET

NAME = "cat_allcat"
train, test, feats, cats = load()
y = train[TARGET].values
# numeric copies kept + every feature also as a categorical string
X = train[feats].copy(); T = test[feats].copy()
catcols = []
for f in feats:
    X[f + "_c"] = train[f].astype(str); T[f + "_c"] = test[f].astype(str); catcols.append(f + "_c")

oof = np.zeros(len(train)); pred = np.zeros(len(test))
for k, (tr, va) in enumerate(folds(y)):
    m = CatBoostClassifier(iterations=8000, learning_rate=0.05, depth=7, l2_leaf_reg=5,
                           eval_metric="AUC", task_type="GPU", border_count=254,
                           od_type="Iter", od_wait=300, random_seed=k, verbose=0)
    m.fit(Pool(X.iloc[tr], y[tr], cat_features=catcols), eval_set=Pool(X.iloc[va], y[va], cat_features=catcols),
          use_best_model=True)
    oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    pred += m.predict_proba(Pool(T, cat_features=catcols))[:, 1] / 5
    print(f"fold {k} auc {roc_auc_score(y[va], oof[va]):.5f} iters {m.best_iteration_}", flush=True)
print(NAME, "CV AUC", round(roc_auc_score(y, oof), 6))
save(NAME, oof, pred, test["id"].values)
