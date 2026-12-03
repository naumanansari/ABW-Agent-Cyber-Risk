"""Mendeley per-turn: leakage estimate (Section VIII-N / IX) and fairness audit by tenure (Section IX-E).
Run after mendeley_turns.py. Writes out/men_turn_extra.json."""
import json, numpy as np, pandas as pd, statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score as A
t = pd.read_pickle('out/men_turn_feat.pkl').drop(columns=['C'])      # column C would shadow the formula C()
t = t.sort_values('t0').reset_index(drop=True)
t['tenure'] = t.groupby('assignee').cumcount()                        # turns the engineer started before this one
d = t[t.L.notna() & t.rho.notna()].copy()
d['excess'] = np.clip(d.rho - 1, 0, None); d['month'] = d.t0.dt.to_period('M').astype(str)
d['R'] = d.sev * (1 + 0.6 * d.B + 0.4 * d.W)
cl = dict(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.assignee)[0]})
res = {}
r = smf.ols('late ~ excess + C(priority) + C(month) + C(assignee)', data=d).fit(**cl)
res['leakage_late_on_excess'] = dict(coef=float(r.params['excess']), ci=r.conf_int().loc['excess'].tolist(), p=float(r.pvalues['excess']))
cut = int(0.6 * len(d)); tau_cap = d.R.iloc[:cut].quantile(0.8)        # capacity threshold: top 20% in training period
d['novice'] = (d.tenure < 50).astype(int)
fa = {}
for nv, g in d.groupby('novice'):
    fa['novice' if nv else 'experienced'] = dict(n=int(len(g)), mean_B=float(g.B.mean()), late=float(g.late.mean()),
                                                 auc_B=float(A(g.late, g.B)), flag_rate_capacity=float((g.R >= tau_cap).mean()))
r = smf.ols('B ~ novice + excess + C(priority) + C(month)', data=d).fit(**cl)
fa['B_gap_novice_adjusted'] = dict(coef=float(r.params['novice']), ci=r.conf_int().loc['novice'].tolist())
r = smf.logit('late ~ B * novice + C(priority)', data=d).fit(disp=0, **cl)
fa['B_x_novice_interaction'] = dict(coef=float(r.params['B:novice']), p=float(r.pvalues['B:novice']))
res['fairness'] = fa
# attribution mix and stability on the full analysis set (same rule and draws as e1_analysis.py)
def driver(cb, cw, floor=0.10, lo=0.35, hi=0.65):
    tot = cb + cw; sh = np.divide(cb, np.where(tot > 0, tot, 1))
    return np.select([tot < floor, sh < lo, sh <= hi], [0, 1, 2], 3)
te = d                                   # full analysis set, as for UCI in e1_analysis.py
cls = driver(0.6 * te.B.values, 0.4 * te.W.values)
rng = np.random.default_rng(7); k = te.nhist.values; draws = []
for _ in range(200):
    Ls = rng.beta(te.L.values * k + 0.5, (1 - te.L.values) * k + 0.5); Es = rng.beta(te.E.values * k + 0.5, (1 - te.E.values) * k + 0.5)
    draws.append(driver(0.6 * np.clip((0.40 * Ls + 0.25 * Es) / 0.65, 0, 1), 0.4 * te.W.values))
conf = (np.array(draws) == cls).mean(axis=0)
names = ['negligible', 'workload', 'balanced', 'behavior']
res['attribution_mix'] = {n: float((cls == i).mean()) for i, n in enumerate(names)}
res['attribution_uncertain_share'] = float((conf < 0.8).mean())
res['paper_tau_flag_rate_test'] = float((d.iloc[cut:].R >= 0.77).mean())
json.dump(res, open('out/men_turn_extra.json', 'w'), indent=1); print(json.dumps(res, indent=1))
