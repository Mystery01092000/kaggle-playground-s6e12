"""Leak-free target encoding helpers (per-value and pairwise)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def _te_fit(key_tr, y_tr, prior, m):
    s = pd.DataFrame({"k": key_tr, "y": y_tr}).groupby("k")["y"].agg(["sum", "count"])
    return (s["sum"] + prior * m) / (s["count"] + m)


def te_fold(keys_tr, y_tr, keys_apply, m=20, inner=5, seed=0):
    """keys_*: dict name->np.array. Returns (tr_feats, [apply_feats...]) DataFrames.
    Train rows get inner-fold OOF encodings; apply sets get full-train encodings."""
    prior = y_tr.mean()
    out_tr = {}
    out_ap = [dict() for _ in keys_apply]
    skf = StratifiedKFold(inner, shuffle=True, random_state=seed)
    splits = list(skf.split(np.zeros(len(y_tr)), y_tr))
    for name, k in keys_tr.items():
        enc = np.full(len(k), prior)
        for a, b in splits:
            mp = _te_fit(k[a], y_tr[a], prior, m)
            enc[b] = pd.Series(k[b]).map(mp).fillna(prior).values
        out_tr["te_" + name] = enc
        mp = _te_fit(k, y_tr, prior, m)
        for i, ka in enumerate(keys_apply):
            out_ap[i]["te_" + name] = pd.Series(ka[name]).map(mp).fillna(prior).values
    return pd.DataFrame(out_tr), [pd.DataFrame(d) for d in out_ap]


def make_keys(df, feats, pairs):
    keys = {f: df[f].astype(str).values for f in feats}
    for a, b in pairs:
        keys[f"{a}__{b}"] = (df[a].astype(str) + "_" + df[b].astype(str)).values
    return keys
