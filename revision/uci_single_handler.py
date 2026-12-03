"""UCI check for the unit-of-analysis decision (Section IX-A): held-out ABW AUC on tickets handled by one
person only (reassignment_count = 0), where ticket = person. Writes out/uci_single_handler.json."""
import json, pandas as pd
from sklearn.metrics import roc_auc_score as A
f = pd.read_pickle('out/uci_feat.pkl'); d = f[f.beh_ok & f.wl_ok].sort_values('t0').reset_index(drop=True)
te = d.iloc[int(0.6 * len(d)):].copy(); te['R'] = te.sev * (1 + 0.6 * te.B + 0.4 * te.W); s = te.reassign == 0
res = dict(n_test=int(len(te)), auc_all=float(A(te.breach, te.R)), n_single=int(s.sum()),
           auc_single=float(A(te.breach[s], te.R[s])), breach_rate_single=float(te.breach[s].mean()))
json.dump(res, open('out/uci_single_handler.json', 'w'), indent=1); print(res)
