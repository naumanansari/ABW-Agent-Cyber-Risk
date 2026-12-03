"""Real-data figure of the revision: AUC among items of equal severity, severity alone vs ABW fused score,
for the synthetic study (../data/severity_stratified.csv), UCI (out/e1_uci.json) and Mendeley per turn
(out/final_turn_Ticket_HDService_Service_p75.json). Writes ../figures/fig_same_severity.png."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
s = pd.read_csv('../data/severity_stratified.csv').groupby('seed')[['auc_sev', 'auc_abw']].mean().mean()
u = json.load(open('out/e1_uci.json'))['heldout']
m = json.load(open('out/final_turn_Ticket_HDService_Service_p75.json'))['heldout']
sev = [s.auc_sev, u['M1 severity-only']['band_auc'], m['priority only']['band_auc']]
abw = [s.auc_abw, u['M4 ABW (fixed weights)']['band_auc'], m['ABW Eq.1 fixed']['band_auc']]
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666'})
lab = ['Synthetic\n(manuscript)', 'UCI\n(real, per ticket)', 'Mendeley\n(real, per engineer turn)']
x = np.arange(3); w = 0.36
fig, ax = plt.subplots(figsize=(7, 3.8))
b1 = ax.bar(x - w / 2 - 0.01, sev, w, color='#9AA5B1', label='Severity alone')
b2 = ax.bar(x + w / 2 + 0.01, abw, w, color='#2A7DE1', label="ABW fused score $R'$")
for b, v in list(zip(b1, sev)) + list(zip(b2, abw)):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f'{v:.3f}', ha='center', fontsize=11)
for i in range(3):
    ax.text(x[i] + w / 2 + 0.01, abw[i] + 0.035, f'+{abw[i] - sev[i]:.3f}', ha='center', fontsize=11, color='#1d5fae', fontweight='bold')
ax.axhline(0.5, color='#999', ls='--', lw=1); ax.set_ylim(0.45, 0.8); ax.set_xticks(x); ax.set_xticklabels(lab)
ax.set_ylabel('AUC among items of equal severity'); ax.grid(axis='y', color='#e6e6e6'); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper left', fontsize=11)
fig.tight_layout(); fig.savefig('../figures/fig_same_severity.png', dpi=220)
print('severity', [round(v, 3) for v in sev], 'ABW', [round(v, 3) for v in abw])
