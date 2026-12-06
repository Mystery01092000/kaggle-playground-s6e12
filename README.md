# Kaggle Playground S6E12 — Predicting Employee Attrition

Solution code for [Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12)
(binary classification, metric: ROC AUC; 700k train / 300k test rows, synthetic data derived from the
[Employee Attrition & HR Analytics 2026](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) dataset).

## Validation protocol

- 5-fold stratified CV (seed 42), **identical folds for every model** so OOF predictions can be stacked.
- Target encodings are computed with an inner K-fold inside each outer training fold (no leakage).
- The NN uses a fixed epoch budget (no early stopping on the validation fold), so its OOF is unbiased.
- The stacker is evaluated with its own nested CV under two different fold seeds.

## Results (5-fold CV AUC)

| Model | Script | CV AUC |
|---|---|---|
| LightGBM baseline | `src/lgb_base.py` | 0.83559 |
| LightGBM + nested per-value / pairwise target encoding | `src/lgb_te.py` | 0.83577 |
| LightGBM + original-data model scores | `src/lgb_v2.py of` | 0.83583 |
| XGBoost (GPU) | `src/xgb_base.py` | 0.83599 |
| Spline GLM -> shallow LightGBM boosted from GLM logit | `src/glm_boost.py` | 0.83622 |
| CatBoost (GPU), every feature also as categorical | `src/cat_allcat.py` | 0.83635 |
| MLP with per-value embeddings (GPU) | `src/nn.py` | 0.83200 |
| **Logistic-regression stack of OOF logits** | `src/blend.py` | **0.83674** |

Key observations:
- All features are low-cardinality (synthetic data), so treating numerics as categoricals helps CatBoost.
- The original 5k-row dataset alone (logistic regression) already reaches 0.816 AUC on the competition data.
- Boosting shallow trees on top of a spline GLM matches CatBoost while being very different -> strong stack member.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
# put train.csv, test.csv, sample_submission.csv in data/ and the original CSV in data/original/
cd src
python cat_allcat.py; python glm_boost.py; python lgb_te.py; python xgb_base.py 0; python nn.py 0
python blend.py lgb_te xgb_s0 cat_allcat glm_boost nn_s0   # writes submissions/stack_lr.csv
```

Competition data is not included (see competition rules).
