"""E2 - planted-cause test of attribution on REAL ticket timelines (UCI), Section VIII-O.

Real: assignees, assignment/resolution times, open-ticket load (rho), off-hours share,
switching, priorities. Injected: each assignee's latent handling deficit theta_a and the
ticket handling outcomes it produces (optionally contaminated by real load), and an
escalation hazard whose functional form differs from Eq. (1):

    h = s * exp(a_b*theta) * max(rho,1)^a_w           (multiplicative, with interaction)

Ground-truth driver is INTERVENTIONAL and computed from h, not from Eq. (3):
    d_b = (h - h|theta=0)/s ,  d_w = (h - h|rho<=1)/s
so the reference no longer applies the scorer's own rule to latent inputs.
Methods are compared on the 3-class problem (workload / balanced / behavior) over
instances whose true adjustment exceeds the 0.10 floor.
"""
import sys, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
warnings.filterwarnings('ignore')

A_B, A_W = 1.0, 0.9
RAW = ['sev', 'L', 'E', 'rho', 'O', 'X']
SEEDS = range(1, 7)


def share_cls(cb, cw):
    cb, cw = np.maximum(cb, 0), np.maximum(cw, 0); tot = cb + cw
    sh = np.where(tot > 0, cb / np.where(tot > 0, tot, 1), 0.5)
    return np.select([sh < 0.35, sh <= 0.65], [1, 2], 3)


def mf1(t, p, classes=(1, 2, 3)):
    f = []
    for c in classes:
        tp = ((t == c) & (p == c)).sum(); fp = ((t != c) & (p == c)).sum(); fn = ((t == c) & (p != c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        f.append(0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    return float(np.mean(f)), float(((t == 1) & (p == 1)).sum() / max((t == 1).sum(), 1))


def simulate(f, seed, gamma):
    rng = np.random.default_rng(seed)
    ass = f.assignee.unique(); th_a = dict(zip(ass, rng.beta(2, 6, len(ass))))
    th = f.assignee.map(th_a).values
    ex = np.clip(f.rho.fillna(1).values - 1, 0, None)
    late = (rng.random(len(f)) < np.clip(th + gamma * ex, 0, 1)).astype(int)
    reo = (rng.random(len(f)) < np.clip(0.15 * th, 0, 1)).astype(int)
    L = np.full(len(f), np.nan); E = np.full(len(f), np.nan)
    for a, idx in f.groupby('assignee').groups.items():
        idx = np.asarray(idx)
        t0 = f.t0.values[idx]; t1 = f.t1.values[idx]
        o = np.argsort(t1); t1s = t1[o]
        cl = np.concatenate([[0], np.cumsum(late[idx][o])]); cr = np.concatenate([[0], np.cumsum(reo[idx][o])])
        k = np.searchsorted(t1s, t0, side='left'); lo = np.maximum(k - 10, 0); m = k - lo
        with np.errstate(invalid='ignore', divide='ignore'):
            L[idx] = np.where(m >= 5, (cl[k] - cl[lo]) / np.maximum(m, 1), np.nan)
            E[idx] = np.where(m >= 5, (cr[k] - cr[lo]) / np.maximum(m, 1), np.nan)
    g = f.assign(theta=th, late=late, L=L, E=E).copy()
    g = g[g.L.notna() & g.rho.notna()].copy()
    g['O'] = g.O.fillna(g.O.median())
    s = g.sev.values; rp = np.maximum(g.rho.values, 1)
    h = s * np.exp(A_B * g.theta.values) * rp ** A_W
    db = (h - s * rp ** A_W) / s; dw = (h - s * np.exp(A_B * g.theta.values)) / s
    g['truth'] = np.where(db + dw < 0.10, 0, share_cls(db, dw))
    hm = np.quantile(h, 0.70)
    g['y'] = (rng.random(len(g)) < 1 / (1 + np.exp(-(8 * (h - hm) / h.std() * 0.5 + rng.normal(0, 0.15, len(g)))))).astype(int)
    g['B'] = np.clip((0.40 * g.L + 0.25 * g.E) / 0.65, 0, 1)
    g['W'] = np.clip(0.5 * (g.rho - 1) + 0.3 * g.O + 0.2 * g.X, 0, 1)
    return g.sort_values('t0').reset_index(drop=True)


def gamma_hat(g):
    ex = np.clip(g.rho - 1, 0, None)
    exd = ex - ex.groupby(g.assignee).transform('mean')
    # the agent only sees its own past outcomes; the diagnostic uses each ticket's own late flag
    yd = g.late - g.late.groupby(g.assignee).transform('mean')
    return float((exd * yd).sum() / (exd ** 2).sum())


def decompose(model, X, cols_b, cols_w, ideal):
    def logit(Z):
        p = np.clip(model.predict_proba(Z)[:, 1], 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
    base = logit(X)
    Xb = X.copy(); Xw = X.copy()
    for c in cols_b:
        Xb[c] = ideal[c]
    for c in cols_w:
        Xw[c] = ideal[c]
    return base - logit(Xb), base - logit(Xw)


def run():
    from interpret.glassbox import ExplainableBoostingClassifier
    f = pd.read_pickle('out/uci_feat.pkl').sort_values('t0').reset_index(drop=True)
    rows = []
    ideal = dict(L=0.0, E=0.0, rho=1.0, O=0.0, X=1 / 6)
    for gamma in [0.0, 0.065, 0.2, 0.5]:
        for sd in SEEDS:
            g = simulate(f, sd, gamma)
            cut = int(0.6 * len(g)); tr, te = g.iloc[:cut], g.iloc[cut:]
            live = te.truth.values > 0; t = te.truth.values[live]
            r = dict(gamma=gamma, seed=sd, n_test_live=int(live.sum()),
                     truth_mix={int(c): float((t == c).mean()) for c in (1, 2, 3)})
            # ABW fixed rule
            p = share_cls(0.6 * te.B.values, 0.4 * te.W.values)[live]
            r['ABW_f1'], r['ABW_wlrec'] = mf1(t, p)
            gh = gamma_hat(tr); r['gamma_hat'] = gh
            Badj = np.clip(te.B - 0.40 / 0.65 * max(gh, 0) * np.clip(te.rho - 1, 0, None), 0, 1)
            p = share_cls(0.6 * Badj.values, 0.4 * te.W.values)[live]
            r['ABWcorr_f1'], r['ABWcorr_wlrec'] = mf1(t, p)
            for n_lab in [50, 200, len(tr)]:
                sub = tr if n_lab >= len(tr) else tr.sample(n_lab, random_state=sd)
                tag = 'all' if n_lab >= len(tr) else str(n_lab)
                if sub.y.nunique() < 2:
                    continue
                models = {'calib_additive': make_pipeline(StandardScaler(), LogisticRegression()).fit(sub[RAW], sub.y)}
                if tag == 'all':
                    models['ebm'] = ExplainableBoostingClassifier(interactions=0, random_state=0, n_jobs=4).fit(sub[RAW], sub.y)
                    models['gbm'] = HistGradientBoostingClassifier(random_state=0, learning_rate=0.05, max_leaf_nodes=8,
                                                                   min_samples_leaf=20).fit(sub[RAW], sub.y)
                for nm, m in models.items():
                    cb, cw = decompose(m, te[RAW].copy(), ['L', 'E'], ['rho', 'O', 'X'], ideal)
                    p = share_cls(cb, cw)[live]
                    r[f'{nm}_{tag}_f1'], r[f'{nm}_{tag}_wlrec'] = mf1(t, p)
            rows.append(r)
            print(gamma, sd, {k: round(v, 3) for k, v in r.items() if k.endswith('f1')}, flush=True)
    d = pd.DataFrame(rows); d.drop(columns='truth_mix').to_csv('out/e2_semisynth.csv', index=False)
    s = d.drop(columns='truth_mix').groupby('gamma').agg(['mean', 'std']).round(3)
    out = dict(summary=json.loads(s.to_json(orient='index')), truth_mix_example=rows[0]['truth_mix'])
    json.dump(out, open('out/e2_semisynth.json', 'w'), indent=1)


if __name__ == '__main__':
    run()
