"""GPU MLP: every feature as a learned embedding (per-value) + quantile-normalized numerics. Args: seed"""
import sys, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer
from common import load, folds, save, TARGET

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
dev = "cuda"
train, test, feats, cats = load()
y = train[TARGET].values.astype(np.float32)
full = pd.concat([train[feats], test[feats]], ignore_index=True)
nums = [f for f in feats if f not in cats]
codes = np.column_stack([pd.factorize(full[f])[0] for f in feats]).astype(np.int64)
cards = codes.max(0) + 1
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=0)
numx = qt.fit_transform(full[nums]).astype(np.float32)
n = len(train)
C_tr, C_te, N_tr, N_te = codes[:n], codes[n:], numx[:n], numx[n:]

class Net(nn.Module):
    def __init__(s, d=8):
        super().__init__()
        s.embs = nn.ModuleList([nn.Embedding(int(c), d) for c in cards])
        inp = d * len(cards) + len(nums)
        s.mlp = nn.Sequential(nn.Linear(inp, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(0.3),
                              nn.Linear(512, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.2),
                              nn.Linear(256, 1))
    def forward(s, c, x):
        e = torch.cat([emb(c[:, i]) for i, emb in enumerate(s.embs)] + [x], 1)
        return s.mlp(e).squeeze(1)

def predict(m, C, N):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(C), 32768):
            out.append(m(torch.from_numpy(C[i:i+32768]).to(dev), torch.from_numpy(N[i:i+32768]).to(dev)).float().cpu().numpy())
    return np.concatenate(out)

torch.manual_seed(SEED); np.random.seed(SEED)
t0 = time.time()
oof = np.zeros(n); pred = np.zeros(len(test))
EPOCHS, BS = 5, 2048
for k, (tr, va) in enumerate(folds(y)):
    m = Net().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = EPOCHS * (len(tr) // BS + 1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    Ct, Nt, yt = [torch.from_numpy(a).to(dev) for a in (C_tr[tr], N_tr[tr], y[tr])]
    best, best_state = 0, None
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(len(tr), device=dev)
        for i in range(0, len(tr), BS):
            idx = perm[i:i+BS]
            loss = nn.functional.binary_cross_entropy_with_logits(m(Ct[idx], Nt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if k == 0:
            print(f"  ep {ep} val auc {roc_auc_score(y[va], predict(m, C_tr[va], N_tr[va])):.5f}", flush=True)
    # final epoch used (no val-based selection -> unbiased OOF)
    oof[va] = predict(m, C_tr[va], N_tr[va]); pred += predict(m, C_te, N_te) / 5
    print(f"fold {k} auc {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
sig = lambda z: 1 / (1 + np.exp(-z))
print("nn CV AUC", round(roc_auc_score(y, oof), 6), f"{time.time()-t0:.0f}s")
save(f"nn_s{SEED}", sig(oof), sig(pred), test["id"].values)
