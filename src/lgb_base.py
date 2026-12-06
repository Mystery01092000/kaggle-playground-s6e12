import sys
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from common import load, folds, save, TARGET

train, test, feats, cats = load()
y = train[TARGET].values
print(train.shape, test.shape, "pos rate", y.mean())

params = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=63,
              min_child_samples=100, feature_fraction=0.6, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=5.0, verbose=-1, n_jobs=16)

oof = np.zeros(len(train)); pred = np.zeros(len(test))
for k, (tr, va) in enumerate(folds(y)):
    dtr = lgb.Dataset(train.iloc[tr][feats], y[tr], categorical_feature=cats)
    dva = lgb.Dataset(train.iloc[va][feats], y[va], categorical_feature=cats)
    m = lgb.train(params, dtr, 5000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[va] = m.predict(train.iloc[va][feats], num_iteration=m.best_iteration)
    pred += m.predict(test[feats], num_iteration=m.best_iteration) / 5
    print(f"fold {k} auc {roc_auc_score(y[va], oof[va]):.5f} iters {m.best_iteration}", flush=True)
print("CV AUC", roc_auc_score(y, oof))
imp = sorted(zip(m.feature_importance("gain"), feats), reverse=True)
for g, f in imp: print(f"{f:32s} {g:12.0f}")
save("lgb_base", oof, pred, test["id"].values)
