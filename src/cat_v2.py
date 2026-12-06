"""CatBoost GPU, all features also as categorical. Args: seed depth lr [orows]"""
import sys, time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from common import load, folds, save, TARGET

seed, depth, lr = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
orows = "orows" in sys.argv
NAME = f"cat_d{depth}_lr{lr}_s{seed}" + ("_orows" if orows else "")
train, test, feats, cats, orig = load(with_orig=True)
y = train[TARGET].values

def prep(df):
    X = df[feats].copy()
    for f in feats:
        X[f + "_c"] = df[f].astype(str)
    return X
X, T, XO = prep(train), prep(test), prep(orig)
catcols = [f + "_c" for f in feats]
t0 = time.time()
oof = np.zeros(len(train)); pred = np.zeros(len(test))
for k, (tr, va) in enumerate(folds(y)):
    Xtr, ytr = X.iloc[tr], y[tr]
    if orows:
        Xtr = pd.concat([Xtr, XO], ignore_index=True); ytr = np.concatenate([ytr, orig[TARGET].values])
    m = CatBoostClassifier(iterations=20000, learning_rate=lr, depth=depth, l2_leaf_reg=5,
                           eval_metric="AUC", task_type="GPU", border_count=254, metric_period=50,
                           od_type="Iter", od_wait=400, random_seed=seed, verbose=0)
    m.fit(Pool(Xtr, ytr, cat_features=catcols), eval_set=Pool(X.iloc[va], y[va], cat_features=catcols), use_best_model=True)
    oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    pred += m.predict_proba(Pool(T, cat_features=catcols))[:, 1] / 5
    print(f"fold {k} auc {roc_auc_score(y[va], oof[va]):.5f} iters {m.best_iteration_}", flush=True)
print(NAME, "CV AUC", round(roc_auc_score(y, oof), 6), f"{time.time()-t0:.0f}s")
save(NAME, oof, pred, test["id"].values)
