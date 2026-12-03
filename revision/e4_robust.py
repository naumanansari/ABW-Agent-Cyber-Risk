"""E4b - estimated load correction when contamination is NOT linear in load excess."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, '../code')
import abw_sim2 as A
import e34_sim as E

def gen_form(seed, spill, form):
    g = E.gen(seed, 0.0)       # clean draw, then re-draw L and C with a nonlinear contamination
    rng = np.random.default_rng(seed + 999)
    ex = np.clip(g['rho'] - 1, 0, None)    # observed excess as proxy of the true one
    th = None
    return g

rows = []
for form in ['linear', 'quadratic', 'step']:
    for spill in [0.3, 0.5]:
        for sd in E.SEEDS[:15]:
            rng = np.random.default_rng(sd)
            th_a = rng.beta(A.SKILL_A, A.SKILL_B, size=A.N_ADMINS); idx = rng.integers(0, A.N_ADMINS, size=A.N_INSTANCES); th = th_a[idx]
            over = rng.random(A.N_INSTANCES) < A.OVERLOAD_P
            rho = np.clip(np.where(over, rng.normal(A.RHO_OVER_MU, A.RHO_OVER_SD, A.N_INSTANCES), rng.normal(A.RHO_NORM_MU, A.RHO_NORM_SD, A.N_INSTANCES)), A.RHO_LO, A.RHO_HI)
            ex = np.clip(rho - 1, 0, None)
            c = {'linear': spill * ex, 'quadratic': spill * 1.5 * ex ** 2, 'step': spill * 0.6 * (ex > 0.4)}[form]
            L = rng.binomial(10, A.clip01(th + c)) / 10; C = rng.binomial(10, A.clip01(0.9 * th + c)) / 10
            Ec = rng.poisson(th * 1.5)
            Ot = A.clip01(0.6 * ex); Xt = A.clip01(0.5 * ex)
            g = dict(idx=idx, L=L, C=C, Ec=Ec, rho=rho + rng.normal(0, 0.1, len(rho)), O=A.clip01(Ot + rng.normal(0, .08, len(rho))),
                     X=A.clip01(Xt + rng.normal(0, .08, len(rho))), tickets=10,
                     truth=A.driver_class(0.6 * th, 0.4 * A.workload_score(rho, Ot, Xt)))
            gh, corr = E.gamma_hat(g)
            p0, _ = E.classify(g, 0.0); p1, _ = E.classify(g, max(gh, 0))
            m0, m1 = E.metrics(g['truth'], p0), E.metrics(g['truth'], p1)
            rows.append(dict(form=form, spill=spill, seed=sd, gamma_hat=gh, unc_wl=m0['wl_recall'], cor_wl=m1['wl_recall'], unc_f1=m0['macro_f1'], cor_f1=m1['macro_f1']))
d = pd.DataFrame(rows); s = d.groupby(['form', 'spill']).mean(numeric_only=True).drop(columns='seed').round(3)
print(s); s.reset_index().to_csv('out/e4b_robust.csv', index=False)
