"""Original-dataset helpers: load in comp encoding, fit models on original, score comp rows."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import DATA, TARGET


def load_orig_raw():
    o = pd.read_csv(DATA / "original" / "employee_attrition_hr_2026.csv").drop(columns=["employee_id"])
    o[TARGET] = (o[TARGET] == "Yes").astype(int)
    return o


def orig_scores(raw_train, raw_test, feats):
    """Features from models trained ONLY on the original data (no comp labels -> no leakage)."""
    o = load_orig_raw()
    Xo = pd.get_dummies(o[feats], drop_first=True).astype(float)
    cols = Xo.columns
    out = []
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)).fit(Xo, o[TARGET])
    import lightgbm as lgb
    gbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=7, min_child_samples=40,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1).fit(Xo, o[TARGET])
    for df in (raw_train, raw_test):
        X = pd.get_dummies(df[feats], drop_first=True).astype(float).reindex(columns=cols, fill_value=0)
        p = lr.decision_function(X)
        g = gbm.predict_proba(X)[:, 1]
        out.append(pd.DataFrame({"orig_lr_logit": p, "orig_gbm": g}))
    return out
