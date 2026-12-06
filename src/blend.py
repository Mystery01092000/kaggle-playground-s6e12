"""Ensemble OOFs. Reports honest nested-CV AUC for the LR stacker, plus hill-climb weights.
Usage: python blend.py name1 name2 ...   (no args = all in oof/)"""
import sys
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import load, OOF, SUB, TARGET

y = (pd.read_csv(OOF.parent / "data" / "train.csv", usecols=[TARGET])[TARGET] == "Yes").astype(int).values
ids = pd.read_csv(OOF.parent / "data" / "test.csv", usecols=["id"])["id"].values
names = sys.argv[1:] or sorted(p.name[:-8] for p in OOF.glob("*_oof.npy"))
O = np.column_stack([np.load(OOF / f"{n}_oof.npy") for n in names])
T = np.column_stack([np.load(OOF / f"{n}_test.npy") for n in names])
for i, n in enumerate(names):
    print(f"{n:28s} {roc_auc_score(y, O[:, i]):.6f}")
L = logit(np.clip(O, 1e-6, 1 - 1e-6)); LT = logit(np.clip(T, 1e-6, 1 - 1e-6))

# nested CV for stacker (different seed from base folds to stress-test)
for seed in (7, 99):
    oof = np.zeros(len(y)); fold_aucs = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(L, y):
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(L[a], y[a])
        oof[b] = lr.decision_function(L[b]); fold_aucs.append(roc_auc_score(y[b], oof[b]))
    print(f"LR stack seed{seed}: CV {roc_auc_score(y, oof):.6f}  fold std {np.std(fold_aucs):.5f}")
lr = LogisticRegression(C=1.0, max_iter=2000).fit(L, y)
print("stack coefs", dict(zip(names, np.round(lr.coef_[0], 3))))
pred = 1 / (1 + np.exp(-lr.decision_function(LT)))

# hill climbing on ranks for comparison
R = np.column_stack([pd.Series(O[:, i]).rank(pct=True).values for i in range(O.shape[1])])
best = int(np.argmax([roc_auc_score(y, R[:, i]) for i in range(R.shape[1])]))
w = np.zeros(len(names)); w[best] = 1; cur = roc_auc_score(y, R @ w)
for _ in range(30):
    gains = [roc_auc_score(y, R @ (w + np.eye(len(names))[i] * 0.1)) for i in range(len(names))]
    i = int(np.argmax(gains))
    if gains[i] <= cur + 1e-7: break
    w[i] += 0.1; cur = gains[i]
print(f"hill-climb rank AUC {cur:.6f} (in-sample)  weights", dict(zip(names, np.round(w / w.sum(), 3))))
pd.DataFrame({"id": ids, TARGET: pred}).to_csv(SUB / "stack_lr.csv", index=False)
print("wrote submissions/stack_lr.csv")
