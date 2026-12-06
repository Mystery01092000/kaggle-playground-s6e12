import sys, time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from common import load, folds, save, TARGET

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
train, test, feats, cats = load()
y = train[TARGET].values
X, T = train[feats].copy(), test[feats].copy()
for c in cats:
    X[c] = X[c].astype("category"); T[c] = pd.Categorical(T[c], categories=X[c].cat.categories)
params = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda",
              learning_rate=0.02, max_depth=6, min_child_weight=20, subsample=0.8,
              colsample_bytree=0.5, reg_lambda=10, max_cat_to_onehot=8, seed=SEED)
t0 = time.time()
oof = np.zeros(len(train)); pred = np.zeros(len(test))
dte = xgb.DMatrix(T, enable_categorical=True)
for k, (tr, va) in enumerate(folds(y)):
    dtr = xgb.DMatrix(X.iloc[tr], y[tr], enable_categorical=True)
    dva = xgb.DMatrix(X.iloc[va], y[va], enable_categorical=True)
    m = xgb.train(params, dtr, 10000, evals=[(dva, "va")], early_stopping_rounds=300, verbose_eval=False)
    rng = (0, m.best_iteration + 1)
    oof[va] = m.predict(dva, iteration_range=rng); pred += m.predict(dte, iteration_range=rng) / 5
    print(f"fold {k} auc {roc_auc_score(y[va], oof[va]):.5f} iters {m.best_iteration}", flush=True)
print("xgb CV AUC", round(roc_auc_score(y, oof), 6), f"{time.time()-t0:.0f}s")
save(f"xgb_s{SEED}", oof, pred, test["id"].values)
