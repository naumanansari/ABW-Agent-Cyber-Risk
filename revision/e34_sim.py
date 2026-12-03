"""E3 (stronger baselines in simulation) and E4 (uncertainty, abstention, label-free
confounding diagnostic, estimated load correction). Uses the released generator."""
import sys, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
warnings.filterwarnings('ignore')
sys.path.insert(0, '../code')
import abw_sim2 as A

SEEDS = list(range(1, 31))
RAW = ['s', 'L_obs', 'C_obs', 'E_obs', 'rho_obs', 'O_obs', 'X_obs']
GRID = dict(learning_rate=[0.02, 0.05, 0.1, 0.2], max_depth=[2, 3, 4, None], max_leaf_nodes=[8, 15, 31],
            min_samples_leaf=[10, 20, 50, 100], l2_regularization=[0, 0.1, 1, 10], max_iter=[100, 200, 400])


def band(y, s, sc):
    edges = np.quantile(s, np.linspace(0, 1, 11)); v = []
    for i in range(10):
        m = (s >= edges[i]) & ((s <= edges[i + 1]) if i == 9 else (s < edges[i + 1]))
        if m.sum() >= 30 and len(np.unique(y[m])) == 2:
            v.append(roc_auc_score(y[m], sc[m]))
    return float(np.mean(v))


def e3():
    from interpret.glassbox import ExplainableBoostingClassifier
    from pygam import LogisticGAM, s as S
    rows, lc = [], []
    for sd in SEEDS:
        d = A.run_simulation(sd)
        X = pd.DataFrame({k: d[k] for k in RAW}); y = d['y']
        n = len(y); perm = np.random.default_rng(1000 + sd).permutation(n); tr, te = perm[:n // 2], perm[n // 2:]
        P = {}
        P['M4 ABW'] = d['R_obs'][te]
        P['M1 severity'] = d['s'][te]
        P['Logistic raw'] = make_pipeline(StandardScaler(), LogisticRegression()).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        P['EBM'] = ExplainableBoostingClassifier(interactions=0, random_state=0, n_jobs=4).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        terms = S(0)
        for j in range(1, X.shape[1]):
            terms += S(j, n_splines=8)
        P['Spline GAM'] = LogisticGAM(terms).gridsearch(X.values[tr], y[tr], progress=False, lam=np.logspace(-2, 3, 6)).predict_proba(X.values[te])
        rs = RandomizedSearchCV(HistGradientBoostingClassifier(random_state=0, early_stopping=False), GRID, n_iter=30,
                                scoring='roc_auc', cv=StratifiedKFold(4, shuffle=True, random_state=0), random_state=0, n_jobs=4)
        rs.fit(X.iloc[tr], y[tr]); P['GBM tuned'] = rs.predict_proba(X.iloc[te])[:, 1]
        P['GBM default'] = HistGradientBoostingClassifier(random_state=0).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        for k, p in P.items():
            if k in ('M4 ABW', 'M1 severity'):
                lr = LogisticRegression().fit(({'M4 ABW': d['R_obs'], 'M1 severity': d['s']}[k])[tr].reshape(-1, 1), y[tr])
                pb = lr.predict_proba(p.reshape(-1, 1))[:, 1]
            else:
                pb = p
            rows.append(dict(seed=sd, model=k, auc=roc_auc_score(y[te], p), band=band(y[te], d['s'][te], p),
                             brier=brier_score_loss(y[te], pb)))
        # learning curve
        rng = np.random.default_rng(sd)
        for m_ in [25, 50, 100, 200, 400, 800, 1500]:
            sub = tr if m_ >= len(tr) else rng.choice(tr, m_, replace=False)
            if len(np.unique(y[sub])) < 2:
                continue
            r = dict(seed=sd, n=m_, abw=roc_auc_score(y[te], d['R_obs'][te]))
            r['logistic_raw'] = roc_auc_score(y[te], make_pipeline(StandardScaler(), LogisticRegression()).fit(X.iloc[sub], y[sub]).predict_proba(X.iloc[te])[:, 1])
            r['gbm_tuned_params'] = roc_auc_score(y[te], HistGradientBoostingClassifier(random_state=0, **rs.best_params_).fit(X.iloc[sub], y[sub]).predict_proba(X.iloc[te])[:, 1])
            if m_ >= 50:
                r['ebm'] = roc_auc_score(y[te], ExplainableBoostingClassifier(interactions=0, random_state=0, n_jobs=4).fit(X.iloc[sub], y[sub]).predict_proba(X.iloc[te])[:, 1])
            lc.append(r)
        print('e3 seed', sd, flush=True)
    r = pd.DataFrame(rows); r.to_csv('out/e3_sim_models.csv', index=False)
    l = pd.DataFrame(lc); l.to_csv('out/e3_sim_learning_curve.csv', index=False)
    summ = r.groupby('model')[['auc', 'band', 'brier']].agg(['mean', 'std']).round(4)
    lcs = l.groupby('n').mean(numeric_only=True).drop(columns='seed').round(4)
    return dict(models=json.loads(summ.to_json(orient='index')), learning_curve=lcs.reset_index().to_dict('records'))


# ------------------------------------------------------------------ E4
def gen(seed, spill, tickets=10):
    rng = np.random.default_rng(seed)
    th_a = rng.beta(A.SKILL_A, A.SKILL_B, size=A.N_ADMINS)
    idx = rng.integers(0, A.N_ADMINS, size=A.N_INSTANCES); th = th_a[idx]
    over = rng.random(A.N_INSTANCES) < A.OVERLOAD_P
    rho = np.clip(np.where(over, rng.normal(A.RHO_OVER_MU, A.RHO_OVER_SD, A.N_INSTANCES),
                           rng.normal(A.RHO_NORM_MU, A.RHO_NORM_SD, A.N_INSTANCES)), A.RHO_LO, A.RHO_HI)
    Ot = A.clip01(A.OAFTER_SCALE * (rho - 1)); Xt = A.clip01(A.XCTX_SCALE * (rho - 1))
    Bt, Wt = th.copy(), A.workload_score(rho, Ot, Xt)
    ex = np.clip(rho - 1, 0, None)
    L = rng.binomial(tickets, A.clip01(th + spill * ex)) / tickets
    C = rng.binomial(tickets, A.clip01(A.BEHAVIOR_C_SCALE * th + spill * ex)) / tickets
    Ec = rng.poisson(th * A.BEHAVIOR_E_SCALE); E = A.clip01(Ec / A.BEHAVIOR_E_NORM)
    rho_o = rho + rng.normal(0, A.NOISE_RHO, A.N_INSTANCES)
    O = A.clip01(Ot + rng.normal(0, A.NOISE_O, A.N_INSTANCES)); X = A.clip01(Xt + rng.normal(0, A.NOISE_X, A.N_INSTANCES))
    return dict(idx=idx, L=L, C=C, Ec=Ec, rho=rho_o, O=O, X=X, tickets=tickets,
                truth=A.driver_class(A.WB_DEFAULT * Bt, A.WW_DEFAULT * Wt))


def gamma_hat(g):
    """Label-free diagnostic: within-administrator slope of the observed late and
    incomplete rates on observed load excess (administrator fixed effects)."""
    ex = np.clip(g['rho'] - 1, 0, None); idx = g['idx']
    def demean(v):
        m = np.bincount(idx, v) / np.maximum(np.bincount(idx), 1); return v - m[idx]
    exd = demean(ex)
    y = demean((g['L'] + g['C']) / 2)
    return float((exd * y).sum() / (exd ** 2).sum()), float(np.corrcoef(demean(A.behavior_score(g['L'], g['C'], A.clip01(g['Ec'] / 3))), exd)[0, 1])


def classify(g, gam=0.0, draws=0, rng=None):
    ex = np.clip(g['rho'] - 1, 0, None); n = g['tickets']
    W = A.workload_score(g['rho'], g['O'], g['X'])
    def cls(L, C, Ec, Wv):
        B = A.clip01(A.behavior_score(L, C, A.clip01(Ec / 3)) - (A.B_W_LATE + A.B_W_INCOMPLETE) * gam * ex)
        return A.driver_class(A.WB_DEFAULT * B, A.WW_DEFAULT * Wv)
    point = cls(g['L'], g['C'], g['Ec'], W)
    if not draws:
        return point, None
    agree = np.zeros(len(point))
    for _ in range(draws):
        Ls = rng.beta(g['L'] * n + 0.5, (1 - g['L']) * n + 0.5)
        Cs = rng.beta(g['C'] * n + 0.5, (1 - g['C']) * n + 0.5)
        Es = rng.gamma(g['Ec'] + 0.5, 1.0)
        Ws = A.workload_score(g['rho'] + rng.normal(0, A.NOISE_RHO, len(point)),
                              A.clip01(g['O'] + rng.normal(0, A.NOISE_O, len(point))),
                              A.clip01(g['X'] + rng.normal(0, A.NOISE_X, len(point))))
        agree += (cls(Ls, Cs, Es, Ws) == point)
    return point, agree / draws


def metrics(t, p, keep=None):
    if keep is not None:
        t, p = t[keep], p[keep]
    f1 = []
    for c in range(4):
        tp = ((t == c) & (p == c)).sum(); fp = ((t != c) & (p == c)).sum(); fn = ((t == c) & (p != c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        f1.append(0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    wl = (t == 1)
    return dict(acc=float((t == p).mean()), macro_f1=float(np.mean(f1)),
                wl_recall=float((p[wl] == 1).mean()) if wl.any() else np.nan,
                wl_to_balanced=float((p[wl] == 2).mean()) if wl.any() else np.nan)


def e4():
    rows = []
    for spill in [0.0, 0.1, 0.2, 0.3, 0.5]:
        for sd in SEEDS:
            g = gen(sd, spill); rng = np.random.default_rng(500 + sd)
            gh, corr = gamma_hat(g)
            base, conf = classify(g, 0.0, draws=200, rng=rng)
            adj, conf_adj = classify(g, max(gh, 0.0), draws=200, rng=rng)
            t = g['truth']
            r = dict(spill=spill, seed=sd, gamma_hat=gh, within_corr=corr)
            for nm, (p, c) in {'uncorrected': (base, conf), 'estimated_correction': (adj, conf_adj)}.items():
                m = metrics(t, p); r.update({f'{nm}_{k}': v for k, v in m.items()})
                keep = c >= 0.8
                m2 = metrics(t, p, keep); r.update({f'{nm}_abstain_{k}': v for k, v in m2.items()})
                r[f'{nm}_coverage'] = float(keep.mean())
                # workload cases reported as uncertain rather than misattributed
                wl = t == 1
                r[f'{nm}_wl_flagged_uncertain'] = float((~keep[wl]).mean())
            rows.append(r)
        print('e4 spill', spill, flush=True)
    r = pd.DataFrame(rows); r.to_csv('out/e4_sim_uncertainty.csv', index=False)
    return r.groupby('spill').mean(numeric_only=True).drop(columns='seed').round(4).reset_index().to_dict('records')


if __name__ == '__main__':
    out = {}
    if 'e4' in sys.argv:
        out['e4'] = e4()
    if 'e3' in sys.argv:
        out['e3'] = e3()
    for k, v in out.items():
        json.dump(v, open(f'out/{k}_sim.json', 'w'), indent=1)
        print(k, json.dumps(v, indent=1)[:6000])
