"""Spline-GLM (additive logit) fitted in-fold, then shallow LightGBM boosted from the GLM logit (init_score)."""
import sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from common import load, folds, save, TARGET

train, test, feats, cats = load()
y = train[TARGET].values
nums = [f for f in feats if f not in cats]
glm = lambda: make_pipeline(
    ColumnTransformer([("s", SplineTransformer(n_knots=8, degree=3, knots="quantile"), nums),
                       ("c", OneHotEncoder(handle_unknown="ignore"), cats)]),
    StandardScaler(with_mean=False),
    LogisticRegression(C=0.05, max_iter=3000, solver="lbfgs"))
params = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=7, max_depth=3,
              min_child_samples=300, feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=20.0, verbose=-1, n_jobs=16)
t0 = time.time()
oof_g = np.zeros(len(train)); oof = np.zeros(len(train)); pred = np.zeros(len(test)); pred_g = np.zeros(len(test))
for k, (tr, va) in enumerate(folds(y)):
    g = glm().fit(train.iloc[tr][feats], y[tr])
    # inner-OOF GLM logits for the training rows so trees don't boost off an overfit base
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    base_tr = cross_val_predict(glm(), train.iloc[tr][feats], y[tr], cv=StratifiedKFold(3, shuffle=True, random_state=k),
                                method="decision_function", n_jobs=3)
    base_va = g.decision_function(train.iloc[va][feats]); base_te = g.decision_function(test[feats])
    oof_g[va] = base_va; pred_g += base_te / 5
    dtr = lgb.Dataset(train.iloc[tr][feats], y[tr], init_score=base_tr, categorical_feature=cats)
    dva = lgb.Dataset(train.iloc[va][feats], y[va], init_score=base_va, categorical_feature=cats)
    m = lgb.train(params, dtr, 20000, valid_sets=[dva], callbacks=[lgb.early_stopping(400, verbose=False)])
    oof[va] = base_va + m.predict(train.iloc[va][feats], num_iteration=m.best_iteration, raw_score=True)
    pred += (base_te + m.predict(test[feats], num_iteration=m.best_iteration, raw_score=True)) / 5
    print(f"fold {k} glm {roc_auc_score(y[va], base_va):.5f} glm+trees {roc_auc_score(y[va], oof[va]):.5f} iters {m.best_iteration}", flush=True)
sig = lambda z: 1 / (1 + np.exp(-z))
print("GLM CV AUC", round(roc_auc_score(y, oof_g), 6), "| GLM+trees CV AUC", round(roc_auc_score(y, oof), 6), f"{time.time()-t0:.0f}s")
save("glm", sig(oof_g), sig(pred_g), test["id"].values)
save("glm_boost", sig(oof), sig(pred), test["id"].values)
