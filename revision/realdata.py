"""
Real-data validation (E1) - feature construction for the UCI log (one row per ticket).

Builds, for every ticket, the ABW inputs using ONLY information available at the
moment the ticket was assigned (strictly time-ordered, no look-ahead):

  L  fraction of the assignee's last N resolved tickets that breached the target
  E  fraction of those tickets that were reopened
  C  not observable in the log -> omitted, behavior weights renormalised
  rho open-item count at assignment / assignee's own median open count over the
      previous 30 days
  O  share of the assignee's recent activity (last 7 days) in off-hours, where
      off-hours are the low-activity hours-of-week of the whole log (time-zone free)
  X  distinct projects/categories among the assignee's tickets active in the
      previous 24 h, divided by a reference of 6 (the paper's reference load)

Dataset
  UCI  Incident management process enriched event log (Amaral et al., 2018)
  (The Mendeley log is analysed per engineer turn in mendeley_turns.py.)
"""
import numpy as np
import pandas as pd

N_HIST = 10          # tickets in the behavior window (paper default)
MIN_HIST = 5         # fewer prior resolved tickets -> behavior "insufficient data"
BASE_DAYS = 30       # baseline window for rho
ACT_DAYS = 7         # window for O
SWITCH_HOURS = 24    # window for X
X_REF = 6.0
OFF_SHARE = 0.15     # off-hours = least-active hours-of-week holding 15% of activity
B_WL, B_WE = 0.40, 0.25          # Eq. (4) weights for L and E; C omitted
B_NORM = B_WL + B_WE


def _offhours_mask(ts):
    how = ts.dt.dayofweek * 24 + ts.dt.hour
    cnt = how.value_counts().reindex(range(168), fill_value=0).sort_values()
    cum = cnt.cumsum() / cnt.sum()
    off = set(cum[cum <= OFF_SHARE].index)
    return how.isin(off).values, off


def load_uci(path):
    d = pd.read_csv(path, na_values='?', low_memory=False)
    d = d.sort_values(['number', 'sys_mod_count'])
    g = d.groupby('number')
    last = g.tail(1).set_index('number')
    out = pd.DataFrame(index=last.index)
    out['assignee'] = g['assigned_to'].agg(lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan)
    fmt = '%d/%m/%Y %H:%M'
    out['t0'] = pd.to_datetime(last['opened_at'], format=fmt, errors='coerce')
    out['t1'] = pd.to_datetime(last['resolved_at'], format=fmt, errors='coerce')
    out['breach'] = (~last['made_sla'].astype(bool)).astype(int)
    out['reopened'] = (last['reopen_count'] > 0).astype(int)
    out['priority'] = last['priority'].str[0].astype(int)
    out['sev'] = out['priority'].map({1: 0.9, 2: 0.7, 3: 0.5, 4: 0.3})
    out['project'] = last['category']
    out['group'] = last['assignment_group']
    out['reassign'] = last['reassignment_count']
    out['nmods'] = last['sys_mod_count']
    st = d.groupby('number')['incident_state'].agg(set)
    out['blocked'] = st.apply(lambda s: int(bool(s & {'Awaiting Vendor', 'Awaiting Problem',
                                                       'Awaiting User Info', 'Awaiting Evidence'})))
    out['blocked_vendor'] = st.apply(lambda s: int(bool(s & {'Awaiting Vendor', 'Awaiting Problem'})))
    # activity timestamps per assignee: every update made while the ticket was assigned to them
    act = d[['number', 'assigned_to', 'sys_updated_at']].dropna()
    act = act.rename(columns={'assigned_to': 'assignee'})
    act['ts'] = pd.to_datetime(act['sys_updated_at'], format=fmt, errors='coerce')
    out = out.dropna(subset=['assignee', 't0', 't1'])
    out = out[out.t1 >= out.t0]
    return out.reset_index(names='ticket'), act[['assignee', 'ts']].dropna()


def build_features(t, act):
    """Time-ordered ABW inputs for every ticket in t."""
    t = t.sort_values('t0').reset_index(drop=True).copy()
    off_mask, _ = _offhours_mask(act['ts'])
    act = act.assign(off=off_mask)
    n = len(t)
    cols = {k: np.full(n, np.nan) for k in ['L', 'E', 'nhist', 'open', 'rho', 'O', 'X', 'tenure']}
    for a, idx in t.groupby('assignee').groups.items():
        sub = t.loc[idx]
        t0 = sub['t0'].values; t1 = sub['t1'].values
        o1 = np.argsort(t1); t1s = t1[o1]
        br = sub['breach'].values[o1]; ro = sub['reopened'].values[o1]
        cbr = np.concatenate([[0], np.cumsum(br)]); cro = np.concatenate([[0], np.cumsum(ro)])
        t0s = np.sort(t0)
        k = np.searchsorted(t1s, t0, side='left')          # resolved strictly before assignment
        lo = np.maximum(k - N_HIST, 0); m = k - lo
        with np.errstate(invalid='ignore', divide='ignore'):
            cols['L'][idx] = np.where(m > 0, (cbr[k] - cbr[lo]) / m, np.nan)
            cols['E'][idx] = np.where(m > 0, (cro[k] - cro[lo]) / m, np.nan)
        cols['nhist'][idx] = m
        cols['tenure'][idx] = np.searchsorted(t0s, t0, side='left')   # tickets ever assigned before
        # open count at each assignment: started before, not yet resolved
        started = np.searchsorted(t0s, t0, side='left')
        resolved = np.searchsorted(t1s, t0, side='right')
        openc = (started - resolved).astype(float)
        cols['open'][idx] = openc
        # baseline: median open count at this assignee's assignments in previous BASE_DAYS
        order = np.argsort(t0); ts_o = t0[order]; op_o = openc[order]
        base = np.full(len(t0), np.nan)
        win = np.timedelta64(BASE_DAYS, 'D')
        j0 = np.searchsorted(ts_o, ts_o - win, side='left')
        for q in range(len(ts_o)):
            if q - j0[q] >= 5:
                base[q] = np.median(op_o[j0[q]:q])
        rb = np.full(len(t0), np.nan); rb[order] = base
        cols['rho'][idx] = (openc + 1.0) / (np.nan_to_num(rb, nan=np.nan) + 1.0)
        # X: distinct projects among tickets active in the previous 24 h
        proj = sub['project'].astype(str).values
        win2 = np.timedelta64(SWITCH_HOURS, 'h')
        xs = np.empty(len(t0))
        for q in range(len(t0)):
            m2 = (t0 <= t0[q]) & (t1 >= t0[q] - win2) & (t0 >= t0[q] - np.timedelta64(30, 'D'))
            xs[q] = len(set(proj[m2]))
        cols['X'][idx] = np.clip(xs / X_REF, 0, 1)
    # O: off-hours share of the assignee's activity in the previous ACT_DAYS
    act = act.sort_values('ts')
    for a, idx in t.groupby('assignee').groups.items():
        aa = act[act.assignee == a]
        if len(aa) == 0:
            continue
        ts = aa['ts'].values; off = np.concatenate([[0], np.cumsum(aa['off'].values)])
        t0 = t.loc[idx, 't0'].values
        hi = np.searchsorted(ts, t0, side='left')
        lo = np.searchsorted(ts, t0 - np.timedelta64(ACT_DAYS, 'D'), side='left')
        cnt = hi - lo
        cols['O'][idx] = np.where(cnt >= 3, (off[hi] - off[lo]) / np.maximum(cnt, 1), np.nan)
    for k, v in cols.items():
        t[k] = v
    t['B'] = np.clip((B_WL * t['L'] + B_WE * t['E']) / B_NORM, 0, 1)
    t['W'] = np.clip(0.50 * (t['rho'] - 1.0) + 0.30 * t['O'].fillna(0) + 0.20 * t['X'], 0, 1)
    t['beh_ok'] = (t['nhist'] >= MIN_HIST)
    t['wl_ok'] = t['rho'].notna()
    return t
