"""Mendeley Help Desk Tickets at engineer-turn level (Section IX; decision 3 of the revision).
Each turn is one engineer's own segment of a ticket (issues_snapshot.csv). All history features use only turns
that ENDED before the current turn STARTED. Writes out/men_turn_feat.pkl and out/final_turn_*.json.
Usage: python mendeley_turns.py [raw/mendeley/] [out/]"""
import json, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from scipy import stats
FOLD = sys.argv[1] if len(sys.argv) > 1 else 'raw/mendeley/'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'out/'
TYPES = sys.argv[3].split(',') if len(sys.argv) > 3 else ['Ticket', 'HD Service', 'Service']
PCT = float(sys.argv[4]) if len(sys.argv) > 4 else 0.75

import os
for _f in ['issues_snapshot.csv', 'issues_snapshot_sample.xlsx']:
    if not os.path.isfile(FOLD + _f):
        raise SystemExit('Missing raw file: revision/' + FOLD + _f + '\n'
                         'Download "Help Desk Tickets" (Abdellatif), version 1, from Mendeley Data (doi:10.17632/btm76zndnt.1), '
                         'unzip it, and place issues_snapshot.csv and issues_snapshot_sample.xlsx in revision/raw/mendeley/ (see README, section 2).\n'
                         'Run this script from the revision/ folder.')
s = pd.read_csv(FOLD + 'issues_snapshot.csv', low_memory=False)
s = s[s.issue_type.isin(TYPES) & s.issue_assignee.notna()].copy()
for c in ['started', 'ended']:
    s[c] = pd.to_datetime(s[c], utc=True, format='ISO8601').dt.tz_localize(None)
s = s.dropna(subset=['started', 'ended']); s = s[s.ended >= s.started]
pr = {'Blocker': 1, 'Highest': 1, 'High': 2, 'Medium': 3, 'unknown': 3, 'Low': 4, 'Lowest': 4}
t = pd.DataFrame({'id': s.id.values, 'turn': s.turn.values, 'assignee': s.issue_assignee.values,
                  't0': s.started.values, 't1': s.ended.values, 'type': s.issue_type.values,
                  'priority': s.issue_priority.map(pr).fillna(3).values, 'project': s.issue_proj.values,
                  'reopen': (s.wfe_reopened.fillna(0).values > 0).astype(int),
                  'nocomment': (s.issue_comments_count.fillna(0).values == 0).astype(int)})
wait = s[['wf_waiting', 'wf_pending_customer_approval']].fillna(0).sum(axis=1).values
t['active'] = np.clip(s.wf_total_time.fillna(0).values - wait, 0, None)
t['sev'] = t.priority.map({1: 0.9, 2: 0.7, 3: 0.5, 4: 0.3})
t = t.sort_values('t0').reset_index(drop=True)
cut_t = t.t0.quantile(0.6)
bench = t[t.t0 <= cut_t].groupby(['type', 'priority']).active.quantile(PCT)
t['late'] = (t.active > pd.Series(list(zip(t.type, t.priority))).map(bench).values).astype(int)

# ---- history features, strictly from turns with t1 < t0 of the current turn
n = len(t); L = np.full(n, np.nan); E = L.copy(); C = L.copy(); nh = np.zeros(n); openc = np.zeros(n); X = np.zeros(n)
for a, g in t.groupby('assignee'):
    idx = g.index.values; t0 = g.t0.values; t1 = g.t1.values
    o = np.argsort(t1); t1s = t1[o]; late = g.late.values[o]; rep = g.reopen.values[o]; noc = g.nocomment.values[o]
    proj = g.project.values
    for k, i in enumerate(idx):
        hi = np.searchsorted(t1s, t0[k], side='left')                     # turns ended strictly before start
        lo = max(hi - 10, np.searchsorted(t1s, t0[k] - np.timedelta64(180, 'D'), side='left'))
        nh[i] = hi - lo
        if hi - lo >= 5:
            L[i] = late[lo:hi].mean(); E[i] = rep[lo:hi].mean(); C[i] = noc[lo:hi].mean()
        openc[i] = ((t0 < t0[k]) & (t1 >= t0[k])).sum()                   # own open turns at start
        w = (t0 < t0[k]) & (t0 >= t0[k] - np.timedelta64(1, 'D'))
        X[i] = min(len(set(proj[w])) / 6, 1)
t['L'], t['E'], t['C'], t['nhist'], t['open'], t['X'] = L, E, C, nh, openc, X
# rho: open count over the assignee's own median open count at turn starts in the previous 90 days
rho = np.full(n, np.nan)
for a, g in t.groupby('assignee'):
    idx = g.index.values; t0 = g.t0.values; oc = g.open.values
    for k, i in enumerate(idx):
        w = (t0 < t0[k]) & (t0 >= t0[k] - np.timedelta64(90, 'D'))
        if w.sum() >= 5:
            rho[i] = (oc[k] + 1) / (np.median(oc[w]) + 1)
t['rho'] = rho
# off-hours share O: reuse the ticket-level activity definition (least active 15% of hour-of-week, first 60% only)
how = t.t0.dt.dayofweek * 24 + t.t0.dt.hour
cnt = how[t.t0 <= cut_t].value_counts().sort_values(); off = set(cnt.index[(cnt.cumsum() / cnt.sum()) <= 0.15])
t['off'] = how.isin(off).astype(int)
O = np.full(n, np.nan)
for a, g in t.groupby('assignee'):
    idx = g.index.values; t0 = g.t0.values; of = g.off.values
    cs = np.concatenate([[0], np.cumsum(of)])
    lo = np.searchsorted(t0, t0 - np.timedelta64(30, 'D'), side='left'); hi = np.arange(len(t0))
    m = hi - lo >= 3; O[idx[m]] = (cs[hi] - cs[lo])[m] / (hi - lo)[m]
t['O'] = O
t['B_withC'] = np.clip(0.40 * t.L + 0.35 * t.C + 0.25 * t.E, 0, 1)
t['B'] = np.clip((0.40 * t.L + 0.25 * t.E) / 0.65, 0, 1); t['B_noC'] = t['B']
t['W'] = np.clip(0.5 * (t.rho - 1) + 0.3 * t.O.fillna(0) + 0.2 * t.X, 0, 1)
t.to_pickle(OUT + 'men_turn_feat.pkl')

# ---- held-out evaluation (first 60% train, last 40% test, by turn start)
d = t[t.L.notna() & t.rho.notna()].copy(); d['O'] = d.O.fillna(d.O.median())
d = d.sort_values('t0').reset_index(drop=True); cut = int(0.6 * len(d)); tr, te = d.iloc[:cut], d.iloc[cut:]
y, yt = tr.late.values, te.late.values
def band(df, p):
    v = [A(g.late, g[p]) for _, g in df.groupby('priority') if g.late.nunique() == 2 and len(g) > 50]
    w = [len(g) for _, g in df.groupby('priority') if g.late.nunique() == 2 and len(g) > 50]
    return float(np.average(v, weights=w))
res = dict(types=TYPES, pct=PCT, n_turns=int(len(t)), n_analysis=int(len(d)), n_assignees=int(d.assignee.nunique()),
           late_rate=float(d.late.mean()), test_start=str(te.t0.min()), n_test=int(len(te)))
te = te.copy(); M = {}
for nm, col in [('priority only', 'sev'), ('L alone (past lateness)', 'L'), ('B', 'B'), ('W', 'W')]:
    te['p'] = te[col]; M[nm] = (A(yt, te.p), band(te, 'p'))
for nm, B in [('ABW Eq.1 fixed', 'B')]:
    te['p'] = te.sev * (1 + 0.6 * te[B] + 0.4 * te.W); M[nm] = (A(yt, te.p), band(te, 'p'))
    te['p'] = 0.6 * te[B] + 0.4 * te.W; M[nm.replace('Eq.1', 'additive')] = (A(yt, te.p), band(te, 'p'))
for nm, cols in [('Logistic (sev,B,W) fitted', ['sev', 'B', 'W']), ('Logistic raw components', ['sev', 'L', 'E', 'rho', 'O', 'X'])]:
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[cols], y)
    te['p'] = m.predict_proba(te[cols])[:, 1]; M[nm] = (A(yt, te.p), band(te, 'p'))
    if nm.startswith('Logistic (sev'):
        cb = m[-1].coef_[0][1] / m[0].scale_[1]; cw = m[-1].coef_[0][2] / m[0].scale_[2]; res['fitted_behavior_share'] = float(cb / (cb + cw))
raw = ['sev', 'L', 'E', 'rho', 'O', 'X']
from pygam import LogisticGAM, s as S_
g = LogisticGAM(S_(0)+S_(1)+S_(2)+S_(3)+S_(4)+S_(5)).fit(tr[raw].values, y)
te['p'] = g.predict_proba(te[raw].values); M['Spline GAM (raw)'] = (A(yt, te.p), band(te, 'p'))
grid = dict(learning_rate=[0.02, 0.05, 0.1, 0.2], max_depth=[2, 3, 4, None], max_leaf_nodes=[8, 15, 31], min_samples_leaf=[20, 50, 100, 200],
            l2_regularization=[0, 0.1, 1, 10], max_iter=[100, 200, 400])  # same search space as e1_analysis.py (UCI)
rs = RandomizedSearchCV(HistGradientBoostingClassifier(random_state=0, early_stopping=False), grid, n_iter=40, scoring='roc_auc', cv=TimeSeriesSplit(4), random_state=0, n_jobs=4).fit(tr[raw], y)
te['p'] = rs.predict_proba(te[raw])[:, 1]; M['GBM tuned (raw)'] = (A(yt, te.p), band(te, 'p'))
res['heldout'] = {k: dict(auc=round(v[0], 3), band_auc=round(v[1], 3)) for k, v in M.items()}
res['corr_L_late_persistence_note'] = 'L is the past late share of the same assignee; the outcome is the same definition on the current turn'

# ---- manager ratings matched to the rated turn (issue id + turn assignee)
x = pd.read_excel(FOLD + 'issues_snapshot_sample.xlsx')
x['started'] = pd.to_datetime(x.started, utc=True, format='ISO8601').dt.tz_localize(None)
mm = x.merge(t[['id', 'assignee', 't0', 'B', 'L', 'W', 'nhist']], left_on=['id', 'assignee', 'started'], right_on=['id', 'assignee', 't0'], how='left')
mm = mm[mm.L.notna()]
out = {}
for zeros in ['excluded', 'kept']:
    q = mm if zeros == 'kept' else mm[(mm.Q1 > 0) & (mm.Q2 > 0) & (mm.Q3 > 0)]
    Q = q[['Q1', 'Q2']].mean(axis=1); low = (Q <= 2).astype(int)
    r = dict(n=int(len(q)), n_assignees=int(q.assignee.nunique()), low_rate=float(low.mean()))
    for col in ['B', 'L']:
        r[f'auc_{col}_low'] = round(A(low, q[col]), 3)
        rho_, p = stats.spearmanr(q[col], Q); r[f'spearman_{col}'] = [round(rho_, 3), float(p)]
    out[zeros] = r
res['manager'] = out
res['manager_rows_rated'] = int(len(x)); res['manager_rows_matched'] = int(len(mm))
res['final_noC']=True
json.dump(res, open(OUT + f"final_turn_{'_'.join(t_.replace(' ', '') for t_ in TYPES)}_p{int(PCT*100)}.json", 'w'), indent=1)
print(json.dumps(res, indent=1))
