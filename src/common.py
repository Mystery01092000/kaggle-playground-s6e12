import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OOF = ROOT / "oof"
SUB = ROOT / "submissions"
OOF.mkdir(exist_ok=True)
SUB.mkdir(exist_ok=True)

TARGET = "attrition"
N_FOLDS = 5
SEED = 42


def load(with_orig=False, raw=False):
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    train[TARGET] = (train[TARGET] == "Yes").astype(int)
    orig = None
    if with_orig:
        orig = pd.read_csv(DATA / "original" / "employee_attrition_hr_2026.csv").drop(columns=["employee_id"])
        orig[TARGET] = (orig[TARGET] == "Yes").astype(int)
        orig = orig[[c for c in train.columns if c != "id"]]
    rawcopy = (train.copy(), test.copy()) if raw else None
    cats = [c for c in train.columns if not pd.api.types.is_numeric_dtype(train[c]) or train[c].dtype == bool]
    cats = [c for c in cats if c != TARGET]
    for c in cats:
        parts = [train[c], test[c]] + ([orig[c]] if orig is not None else [])
        allv = pd.concat(parts).astype(str)
        mapping = {v: i for i, v in enumerate(sorted(allv.unique()))}
        for df in [train, test] + ([orig] if orig is not None else []):
            df[c] = df[c].astype(str).map(mapping).astype("int32")
    feats = [c for c in train.columns if c not in ("id", TARGET)]
    res = [train, test, feats, cats]
    if with_orig:
        res.append(orig)
    if raw:
        res.append(rawcopy)
    return tuple(res)


def folds(y):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def save(name, oof, pred, test_ids):
    np.save(OOF / f"{name}_oof.npy", oof)
    np.save(OOF / f"{name}_test.npy", pred)
    pd.DataFrame({"id": test_ids, TARGET: pred}).to_csv(SUB / f"{name}.csv", index=False)
