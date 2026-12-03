"""Figures added in the revision: Fig. 8 (confounding diagnostic and correction) and supplementary Fig. S1 (real-data learning curves; UCI per ticket, Mendeley per engineer turn).
Run after e1_analysis.py, mendeley_turns.py, mendeley_turns_lc.py and e34_sim.py e4. Writes ../figures/figS1_learning_curves.png and ../figures/fig8_confounding_correction.png"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'axes.axisbelow': True, 'axes.grid.axis': 'y'})
OR, GR, YE, BL = '#F26B38', '#0DB28C', '#F2A900', '#2A7DE1'
WB, WW = 0.6, 0.4

def heldout_hf(ds):
    f = pd.read_pickle(f'out/{ds}_feat.pkl'); d = f[f.beh_ok & f.wl_ok].sort_values('t0').reset_index(drop=True)
    te = d.iloc[int(0.6 * len(d)):]
    return roc_auc_score(te.breach, WB * te.B + WW * te.W)

fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
for ax, ds, title in zip(axs, ['uci', 'men'], ['UCI incident log (SLA breach)', 'Mendeley help desk, per engineer turn']):
    if ds == 'uci':
        lc = pd.read_csv('out/e1_uci_learning_curve.csv').groupby('n').mean()
        abw_line = json.load(open('out/e1_uci.json'))['heldout']['M4 ABW (fixed weights)']['auc']; hf_line = heldout_hf('uci')
    else:  # Mendeley per engineer turn (mendeley_turns_lc.py)
        lc = pd.read_csv('out/men_turn_learning_curve.csv').groupby('n').mean()
        abw_line, hf_line = lc.abw_fixed.iloc[0], lc.abw_hf_only.iloc[0]
    ax.plot(lc.index, lc.logistic_raw, 'o-', c=OR, lw=2.2, label='Logistic (raw telemetry)')
    ax.plot(lc.index, lc.ebm, 's-', c=GR, lw=2.2, label='EBM / GAM')
    ax.plot(lc.index, lc.gbm_tuned_params, '^-', c=YE, lw=2.2, label='Gradient boosting (tuned)')
    ax.axhline(abw_line, c=BL, lw=2.5, label="ABW $R'$, fixed weights (no labels)")
    ax.axhline(hf_line, c=BL, lw=2, ls='--', label='ABW human-factor term only (no labels)')
    ax.set_xscale('log'); ax.set_title(title, fontsize=13); ax.set_xlabel('Labeled training tickets' if ds == 'uci' else 'Labeled training turns')
axs[0].set_ylabel('Held-out AUC')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=11)
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig('../figures/figS1_learning_curves.png', dpi=216)

u = pd.read_csv('out/e4_sim_uncertainty.csv').groupby('spill').mean()
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
ax = axs[0]; x = u.index.values
ax.plot([0, 0.5], [0, 0.5], '--', c='#999', lw=1.5, label='Perfect recovery')
ax.plot(x, u.gamma_hat, 'o-', c=BL, lw=2.5, ms=8, label=r'Estimated $\hat\gamma$ (no labels)')
g_uci = json.load(open('out/e1_uci.json'))['confounding']['breach']['excess']['coef']
g_men = json.load(open('out/men_turn_extra.json'))['leakage_late_on_excess']['coef']
for est, c, lab, va in [(g_uci, OR, f'UCI estimate {g_uci:.3f}', 'bottom'), (g_men, GR, f'Mendeley estimate {g_men:.3f}', 'top')]:
    ax.axhline(est, c=c, ls=':', lw=2.5); ax.text(0.52, est + (0.008 if va == 'bottom' else -0.008), lab, ha='right', va=va, fontsize=11)
ax.set_xlabel(r'True contamination $\gamma$'); ax.set_ylabel(r'Estimated $\hat\gamma$'); ax.set_title('Label-free confounding diagnostic', fontsize=13)
ax.legend(frameon=False, loc='upper left', fontsize=11)
ax = axs[1]
ax.plot(x, 100 * u.uncorrected_wl_recall, 'o-', c=OR, lw=2.5, ms=8, label='Uncorrected')
ax.plot(x, 100 * u.estimated_correction_wl_recall, 's-', c=BL, lw=2.5, ms=8, label='With estimated load correction')
ax.set_ylim(0, 100); ax.set_xlabel(r'True contamination $\gamma$'); ax.set_ylabel('Workload-dominant recall (%)')
ax.set_title('Recovery of workload-dominant cases', fontsize=13); ax.legend(frameon=False, loc='lower left', fontsize=11)
fig.tight_layout(); fig.savefig('../figures/fig8_confounding_correction.png', dpi=216)
print('UCI HF', heldout_hf('uci'))
