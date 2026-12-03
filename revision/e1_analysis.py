"""E1 - validation on the UCI log, one row per ticket (Sections IX-B, IX-D, IX-E). Writes out/e1_uci.json and out/e1_uci_learning_curve.csv.
The Mendeley log is analysed per engineer turn by mendeley_turns.py and mendeley_turns_extra.py."""
import sys, json, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

WB, WW = 0.6, 0.4
RAW = ['sev', 'L', 'E', 'rho', 'O', 'X']
RNG = np.random.default_rng(7)


def auc(y, s):
    return np.nan if len(np.unique(y)) < 2 else roc_auc_score(y, s)


def band_auc(df, col):
    v, w = [], []
    for p, g in df.groupby('priority'):
        if len(g) >= 50 and g.breach.nunique() == 2:
            v.append(auc(g.breach, g[col])); w.append(len(g))
    return float(np.average(v, weights=w)) if v else np.nan


def cluster_boot(df, fn, B=500):
    ids = df.assignee.unique(); grp = {a: g for a, g in df.groupby('assignee')}
    out = []
    for _ in range(B):
        pick = RNG.choice(ids, len(ids), replace=True)
        out.append(fn(pd.concat([grp[a] for a in pick])))
    return np.nanpercentile(out, [2.5, 97.5]).tolist()


def driver(cb, cw, floor=0.10, lo=0.35, hi=0.65):
    tot = cb + cw; sh = np.divide(cb, np.where(tot > 0, tot, 1))
    return np.select([tot < floor, sh < lo, sh <= hi], [0, 1, 2], 3)


def ebm_fit(Xtr, ytr):
    from interpret.glassbox import ExplainableBoostingClassifier
    return ExplainableBoostingClassifier(interactions=0, random_state=0, n_jobs=4).fit(Xtr, ytr)


def gam_fit(Xtr, ytr):
    from pygam import LogisticGAM, s
    terms = s(0)
    for j in range(1, Xtr.shape[1]):
        terms += s(j, n_splines=8)
    return LogisticGAM(terms).gridsearch(np.asarray(Xtr), np.asarray(ytr), progress=False,
                                         lam=np.logspace(-2, 3, 6))


def tuned_hgb(Xtr, ytr):
    grid = dict(learning_rate=[0.02, 0.05, 0.1, 0.2], max_depth=[2, 3, 4, None],
                max_leaf_nodes=[8, 15, 31], min_samples_leaf=[20, 50, 100, 200],
                l2_regularization=[0, 0.1, 1, 10], max_iter=[100, 200, 400])
    rs = RandomizedSearchCV(HistGradientBoostingClassifier(random_state=0, early_stopping=False),
                            grid, n_iter=40, scoring='roc_auc', cv=TimeSeriesSplit(4),
                            random_state=0, n_jobs=4)
    rs.fit(Xtr, ytr)
    return rs.best_estimator_, rs.best_params_


def run(ds):
    f = pd.read_pickle(f'out/{ds}_feat.pkl')
    res = dict(dataset=ds, n_tickets=int(len(f)), n_assignees=int(f.assignee.nunique()),
               coverage_behavior=float(f.beh_ok.mean()), coverage_workload=float(f.wl_ok.mean()))
    d = f[f.beh_ok & f.wl_ok].copy()
    d['O'] = d['O'].fillna(d['O'].median())
    d = d.sort_values('t0').reset_index(drop=True)
    d['R'] = d.sev * (1 + WB * d.B + WW * d.W)
    d['HF'] = WB * d.B + WW * d.W
    res.update(n_analysis=int(len(d)), n_analysis_assignees=int(d.assignee.nunique()),
               breach_rate=float(d.breach.mean()), share_modal_priority=float(d.priority.value_counts(normalize=True).iloc[0]))
    cut = int(0.6 * len(d)); tr, te = d.iloc[:cut].copy(), d.iloc[cut:].copy()
    res['split'] = dict(train=len(tr), test=len(te), test_start=str(te.t0.min()))
    ytr, yte = tr.breach.values, te.breach.values

    # ---- full-sample discrimination (no fitting involved for M1, M4, HF)
    full = {}
    for c in ['sev', 'R', 'HF', 'B', 'W']:
        full[c] = dict(auc=float(auc(d.breach, d[c])), band_auc=band_auc(d, c))
    full['ci_auc_R_minus_sev'] = cluster_boot(d, lambda x: auc(x.breach, x.R) - auc(x.breach, x.sev), 300)
    full['ci_band_R_minus_sev'] = cluster_boot(d, lambda x: band_auc(x, 'R') - band_auc(x, 'sev'), 300)
    res['full_sample'] = full

    # ---- held-out comparison of representations
    models = {}
    sc_tr = {'M1 severity-only': tr.sev, 'M4 ABW (fixed weights)': tr.R}
    sc_te = {'M1 severity-only': te.sev, 'M4 ABW (fixed weights)': te.R}
    pred = {}
    for k in sc_tr:
        lr = LogisticRegression().fit(sc_tr[k].values.reshape(-1, 1), ytr)
        pred[k] = lr.predict_proba(sc_te[k].values.reshape(-1, 1))[:, 1]
    m = make_pipeline(StandardScaler(), LogisticRegression()).fit(tr[['sev', 'B', 'W']], ytr)
    pred['M3 logistic (s,B,W)'] = m.predict_proba(te[['sev', 'B', 'W']])[:, 1]
    coefB, coefW = m[-1].coef_[0][1] / m[0].scale_[1], m[-1].coef_[0][2] / m[0].scale_[2]
    m = make_pipeline(StandardScaler(), LogisticRegression()).fit(tr[RAW], ytr)
    pred['Logistic, raw telemetry'] = m.predict_proba(te[RAW])[:, 1]
    lr_raw = m
    e = ebm_fit(tr[RAW], ytr); pred['EBM (GAM), raw telemetry'] = e.predict_proba(te[RAW])[:, 1]
    try:
        g = gam_fit(tr[RAW].values, ytr); pred['Spline GAM, raw telemetry'] = g.predict_proba(te[RAW].values)
    except Exception as ex:
        res['gam_error'] = str(ex)
    h = HistGradientBoostingClassifier(random_state=0).fit(tr[RAW], ytr)
    pred['GBM default, raw telemetry'] = h.predict_proba(te[RAW])[:, 1]
    hb, hp = tuned_hgb(tr[RAW], ytr); pred['GBM tuned (nested time-series CV)'] = hb.predict_proba(te[RAW])[:, 1]
    res['gbm_best_params'] = {k: (None if v is None else float(v)) for k, v in hp.items()}
    tecopy = te.copy()
    for k, p in pred.items():
        tecopy['p'] = p
        models[k] = dict(auc=float(auc(yte, p)), band_auc=band_auc(tecopy, 'p'),
                         brier=float(brier_score_loss(yte, p)))
    models['No-skill (train base rate)'] = dict(auc=0.5, band_auc=0.5,
                                                brier=float(np.mean((yte - ytr.mean()) ** 2)))
    tecopy['pA'] = pred['M4 ABW (fixed weights)']
    for k in ['GBM tuned (nested time-series CV)', 'Logistic, raw telemetry', 'M1 severity-only']:
        tecopy['pB'] = pred[k]
        models[k]['ci_auc_ABW_minus_this'] = cluster_boot(tecopy, lambda x: auc(x.breach, x.pA) - auc(x.breach, x.pB), 300)
    res['heldout'] = models

    # ---- learning curves (labels needed by fitted models; ABW needs none)
    sizes = [50, 100, 200, 500, 1000, 2000, 5000, len(tr)]
    lc = []
    for n in sizes:
        if n > len(tr):
            continue
        for rep in range(10 if n < len(tr) else 1):
            idx = RNG.choice(len(tr), n, replace=False) if n < len(tr) else np.arange(len(tr))
            sub = tr.iloc[idx]
            if sub.breach.nunique() < 2:
                continue
            row = dict(n=n, rep=rep)
            mm = make_pipeline(StandardScaler(), LogisticRegression()).fit(sub[RAW], sub.breach)
            row['logistic_raw'] = auc(yte, mm.predict_proba(te[RAW])[:, 1])
            mm = make_pipeline(StandardScaler(), LogisticRegression()).fit(sub[['sev', 'B', 'W']], sub.breach)
            row['logistic_sBW'] = auc(yte, mm.predict_proba(te[['sev', 'B', 'W']])[:, 1])
            hh = HistGradientBoostingClassifier(random_state=0, **{k: v for k, v in hp.items()}).fit(sub[RAW], sub.breach)
            row['gbm_tuned_params'] = auc(yte, hh.predict_proba(te[RAW])[:, 1])
            if rep < 3:
                row['ebm'] = auc(yte, ebm_fit(sub[RAW], sub.breach).predict_proba(te[RAW])[:, 1])
            row['abw_fixed'] = auc(yte, te.R)
            lc.append(row)
    lcd = pd.DataFrame(lc); lcd.to_csv(f'out/e1_{ds}_learning_curve.csv', index=False)
    res['learning_curve'] = lcd.groupby('n').mean(numeric_only=True).drop(columns='rep').round(4).reset_index().to_dict('records')

    # ---- weight calibration on the training window
    def wb_hat(x):
        mm = LogisticRegression(C=1e6).fit(x[['sev', 'B', 'W']], x.breach)
        b, w = mm.coef_[0][1], mm.coef_[0][2]
        return b / (b + w) if (b > 0 and w > 0) else (1.0 if w <= 0 < b else (0.0 if b <= 0 < w else np.nan))
    mm = LogisticRegression(C=1e6).fit(tr[['sev', 'B', 'W']], ytr)
    res['calibration'] = dict(coef_sev=float(mm.coef_[0][0]), coef_B=float(mm.coef_[0][1]), coef_W=float(mm.coef_[0][2]),
                              wb_hat=float(wb_hat(tr)), wb_hat_ci=cluster_boot(tr, wb_hat, 300), wb_design=WB)
    # component weights refit
    mm = make_pipeline(StandardScaler(), LogisticRegression()).fit(tr[RAW], ytr)
    res['calibration']['raw_coefs_per_sd'] = dict(zip(RAW, map(float, mm[-1].coef_[0])))
    # weight sweep on train, evaluated on test
    sw = []
    for wb in np.round(np.arange(0, 1.01, 0.1), 2):
        sw.append(dict(wb=float(wb), auc_train=float(auc(ytr, tr.sev * (1 + wb * tr.B + (1 - wb) * tr.W))),
                       auc_test=float(auc(yte, te.sev * (1 + wb * te.B + (1 - wb) * te.W)))))
    res['weight_sweep'] = sw
    # threshold: capacity rule (flag top 20% on train) and cost rule (FN:FP = 3)
    tau_cap = float(np.quantile(tr.R, 0.80))
    flag = te.R >= tau_cap
    res['threshold'] = dict(tau_capacity20=tau_cap, test_flag_rate=float(flag.mean()),
                            test_precision=float(te.breach[flag].mean()), test_recall=float(flag[te.breach == 1].mean()),
                            paper_tau=0.77, paper_tau_flag_rate_test=float((te.R >= 0.77).mean()))
    grid = np.quantile(tr.R, np.linspace(0.01, 0.99, 99))
    cost = [((tr.breach == 1) & (tr.R < g)).sum() * 3 + ((tr.breach == 0) & (tr.R >= g)).sum() for g in grid]
    res['threshold']['tau_cost3'] = float(grid[int(np.argmin(cost))])

    # ---- how workload, complexity and process blocking move the behavioral indicators
    d['excess'] = np.clip(d.rho - 1, 0, None)
    d['month'] = d.t0.dt.to_period('M').astype(str)
    d['logcx'] = np.log1p(d.reassign)
    conf = {}
    for out in ['breach', 'reopened']:
        if d[out].sum() < 50:
            continue
        r = smf.ols(f'{out} ~ excess + O + X + C(priority) + blocked + C(month) + C(assignee)', data=d)\
            .fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.assignee)[0]})
        conf[out] = {k: dict(coef=float(r.params[k]), ci=r.conf_int().loc[k].tolist(), p=float(r.pvalues[k]))
                     for k in ['excess', 'O', 'X', 'blocked']}
    # complexity is measured at closure, so it is used only in this explanatory model
    r = smf.ols('breach ~ excess + logcx + blocked + C(priority) + C(month) + C(assignee)', data=d)\
        .fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.assignee)[0]})
    conf['breach_with_complexity'] = {k: dict(coef=float(r.params[k]), ci=r.conf_int().loc[k].tolist(), p=float(r.pvalues[k]))
                                      for k in ['excess', 'logcx', 'blocked']}
    # label-free confounding diagnostic: within-assignee correlation of B and load excess
    dm = d.assign(Bc=d.B - d.groupby('assignee').B.transform('mean'), Wc=d.excess - d.groupby('assignee').excess.transform('mean'))
    conf['within_assignee_corr_B_excess'] = float(np.corrcoef(dm.Bc, dm.Wc)[0, 1])
    conf['pooled_corr_B_W'] = float(np.corrcoef(d.B, d.W)[0, 1])
    res['confounding'] = conf

    # ---- discriminant check: B should predict handler-attributable breaches better than process-blocked ones
    disc = {}
    for b, g in d.groupby('blocked'):
        disc['blocked' if b else 'not_blocked'] = dict(n=int(len(g)), breach_rate=float(g.breach.mean()),
                                                       auc_B=float(auc(g.breach, g.B)), auc_W=float(auc(g.breach, g.W)))
    res['discriminant'] = disc

    # ---- attribution on real data, with posterior uncertainty for the behavior proportions
    cls = driver(WB * d.B.values, WW * d.W.values)
    res['attribution_mix'] = {n: float((cls == i).mean()) for i, n in enumerate(['negligible', 'workload', 'balanced', 'behavior'])}
    k = d.nhist.values.astype(int)
    draws = []
    for _ in range(200):
        Ls = RNG.beta(d.L.values * k + 0.5, (1 - d.L.values) * k + 0.5)
        Es = RNG.beta(d.E.values * k + 0.5, (1 - d.E.values) * k + 0.5)
        Bs = np.clip((0.40 * Ls + 0.25 * Es) / 0.65, 0, 1)
        draws.append(driver(WB * Bs, WW * d.W.values))
    draws = np.array(draws)
    conf_share = (draws == cls).mean(axis=0)
    res['attribution_uncertain_share'] = float((conf_share < 0.8).mean())
    res['attribution_uncertain_by_class'] = {n: float((conf_share[cls == i] < 0.8).mean()) if (cls == i).any() else None
                                            for i, n in enumerate(['negligible', 'workload', 'balanced', 'behavior'])}

    # ---- fairness audit: tenure and team
    d['novice'] = (d.tenure < 50).astype(int)
    fa = {}
    for nv, g in d.groupby('novice'):
        fa['novice' if nv else 'experienced'] = dict(n=int(len(g)), mean_B=float(g.B.mean()), breach=float(g.breach.mean()),
                                                     auc_B=float(auc(g.breach, g.B)), flag_rate_capacity=float((g.R >= tau_cap).mean()),
                                                     share_behavior_dominant=float((driver(WB * g.B.values, WW * g.W.values) == 3).mean()))
    r = smf.ols('B ~ novice + excess + C(priority) + C(month)', data=d).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.assignee)[0]})
    fa['B_gap_novice_adjusted'] = dict(coef=float(r.params['novice']), ci=r.conf_int().loc['novice'].tolist())
    # calibration within group: does a given B mean the same breach risk for novices and experienced staff?
    r = smf.logit('breach ~ B * novice + C(priority)', data=d).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(d.assignee)[0]})
    fa['B_x_novice_interaction'] = dict(coef=float(r.params['B:novice']), p=float(r.pvalues['B:novice']))
    top = d.group.value_counts().index[:10]
    ga = [auc(g.breach, g.R) for k2, g in d[d.group.isin(top)].groupby('group') if g.breach.nunique() == 2 and len(g) > 100]
    fa['team_auc_R_range'] = [float(np.min(ga)), float(np.max(ga))] if ga else None
    fa['team_n'] = len(ga)
    res['fairness'] = fa
    json.dump(res, open(f'out/e1_{ds}.json', 'w'), indent=1, default=float)
    return res


if __name__ == '__main__':
    for ds in ['uci']:
        r = run(ds)
        print(json.dumps({k: r[k] for k in ['dataset', 'n_analysis', 'breach_rate', 'full_sample', 'heldout']}, indent=1, default=float))
