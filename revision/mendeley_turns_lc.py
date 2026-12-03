"""Learning curves for the Mendeley per-turn analysis (supplementary Fig. S1, right panel).
Uses out/men_turn_feat.pkl from mendeley_turns.py and the same split (first 60% of turns by start time
for training, last 40% held out). Fitted models are trained on random subsets of the training period
(10 repetitions per size; EBM on the first 3); the ABW score needs no labels. Writes out/men_turn_learning_curve.csv."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from interpret.glassbox import ExplainableBoostingClassifier
RNG = np.random.default_rng(7)
t = pd.read_pickle('out/men_turn_feat.pkl')
d = t[t.L.notna() & t.rho.notna()].copy(); d['O'] = d.O.fillna(d.O.median())
d = d.sort_values('t0').reset_index(drop=True); cut = int(0.6 * len(d)); tr, te = d.iloc[:cut], d.iloc[cut:]
raw = ['sev', 'L', 'E', 'rho', 'O', 'X']; yt = te.late.values
grid = dict(learning_rate=[0.02, 0.05, 0.1, 0.2], max_depth=[2, 3, 4, None], max_leaf_nodes=[8, 15, 31], min_samples_leaf=[20, 50, 100, 200],
            l2_regularization=[0, 0.1, 1, 10], max_iter=[100, 200, 400])  # same search space as e1_analysis.py (UCI)
rs = RandomizedSearchCV(HistGradientBoostingClassifier(random_state=0, early_stopping=False), grid, n_iter=40, scoring='roc_auc', cv=TimeSeriesSplit(4), random_state=0, n_jobs=4).fit(tr[raw], tr.late)
hp = rs.best_params_
abw = A(yt, te.sev * (1 + 0.6 * te.B + 0.4 * te.W)); hf = A(yt, 0.6 * te.B + 0.4 * te.W)
lc = []
for n in [50, 100, 200, 500, 1000, 2000, 5000, 10000, len(tr)]:
    for rep in range(10 if n < len(tr) else 1):
        idx = RNG.choice(len(tr), n, replace=False) if n < len(tr) else np.arange(len(tr))
        sub = tr.iloc[idx]
        if sub.late.nunique() < 2:
            continue
        row = dict(n=n, rep=rep)
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(sub[raw], sub.late)
        row['logistic_raw'] = A(yt, m.predict_proba(te[raw])[:, 1])
        h = HistGradientBoostingClassifier(random_state=0, early_stopping=False, **hp).fit(sub[raw], sub.late)
        row['gbm_tuned_params'] = A(yt, h.predict_proba(te[raw])[:, 1])
        if rep < 3:
            e = ExplainableBoostingClassifier(interactions=0, random_state=0, n_jobs=4).fit(sub[raw], sub.late)
            row['ebm'] = A(yt, e.predict_proba(te[raw])[:, 1])
        row['abw_fixed'] = abw; row['abw_hf_only'] = hf
        lc.append(row)
pd.DataFrame(lc).to_csv('out/men_turn_learning_curve.csv', index=False)
print(pd.DataFrame(lc).groupby('n').mean().round(3)); print('best params', hp)
