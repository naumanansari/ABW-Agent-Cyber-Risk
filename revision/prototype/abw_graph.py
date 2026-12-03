"""End-to-end ABW Agent prototype: the eight-node LangGraph workflow of Table 1, an
upstream risk-identification agent, a downstream escalation agent with a human-review
gate, read-only HTTP connectors, a missing-data policy, uncertainty reporting, the
estimated load correction, and a SQLite audit trail that allows exact replay."""
import json, time, sqlite3, hashlib, threading, queue, operator
from typing import Annotated, Optional, TypedDict
import numpy as np
import requests
from langgraph.graph import StateGraph, START, END

CONFIG = dict(version='abw-1.1', wb=0.60, ww=0.40, b_wl=0.40, b_we=0.25, w_load=0.50, w_off=0.30, w_sw=0.20,
              tau=0.77, floor=0.10, lo=0.35, hi=0.65, min_hist=5, gamma_hat=0.065, conf_min=0.80,
              n_draws=100, timeout_s=0.5, retries=2)


def merge(a, b):
    out = dict(a or {}); out.update(b or {}); return out


class State(TypedDict, total=False):
    risk: dict                                   # from the risk-identification agent
    beh_raw: Optional[dict]
    wl_raw: Optional[dict]
    B: Optional[float]; W: Optional[float]
    beh_inputs: Optional[dict]; wl_inputs: Optional[dict]
    R: float; driver: str; driver_confidence: float; decision: str
    rationale: str; flags: Annotated[list, operator.add]
    timings: Annotated[dict, merge]
    connector: Annotated[dict, merge]


# ------------------------------------------------------------------ connectors
class Connector:
    def __init__(self, base, cfg=CONFIG):
        self.base, self.cfg, self.s = base, cfg, requests.Session()

    def get(self, path, params):
        tries, err = 0, None
        for attempt in range(self.cfg['retries'] + 1):
            tries += 1
            try:
                r = self.s.get(self.base + path, params=params, timeout=self.cfg['timeout_s'])
                if r.status_code == 200:
                    return r.json(), dict(tries=tries, ok=True)
                err = f'http{r.status_code}'
            except requests.RequestException as e:
                err = type(e).__name__
            time.sleep(0.02 * (2 ** attempt))
        return None, dict(tries=tries, ok=False, error=err)


def timed(name, fn):
    def wrap(state):
        t = time.perf_counter(); out = fn(state) or {}
        out['timings'] = {name: (time.perf_counter() - t) * 1000}
        return out
    return wrap


def driver_class(cb, cw, c=CONFIG):
    tot = cb + cw
    if tot < c['floor']:
        return 'negligible'
    sh = cb / tot
    return 'workload' if sh < c['lo'] else ('behavior' if sh > c['hi'] else 'balanced')


def compute(beh_inputs, wl_inputs, sev, c=CONFIG, rng=None):
    """Pure deterministic scoring from logged inputs (used live and for audit replay)."""
    flags = []
    B = W = None
    if beh_inputs and beh_inputs['n'] >= c['min_hist']:
        B = min(max((c['b_wl'] * beh_inputs['L'] + c['b_we'] * beh_inputs['E']) / (c['b_wl'] + c['b_we']), 0), 1)
    else:
        flags.append('behavior_insufficient_data')
    if wl_inputs and wl_inputs.get('rho') is not None:
        W = min(max(c['w_load'] * (wl_inputs['rho'] - 1) + c['w_off'] * (wl_inputs.get('O') or 0)
                    + c['w_sw'] * wl_inputs['X'], 0), 1)
        if wl_inputs.get('O') is None:
            flags.append('offhours_missing_imputed_0')
    else:
        flags.append('workload_unavailable')
    excess = max((wl_inputs or {}).get('rho') or 1, 1) - 1
    Badj = None if B is None else min(max(B - c['b_wl'] / (c['b_wl'] + c['b_we']) * c['gamma_hat'] * excess, 0), 1)
    cb = c['wb'] * (Badj or 0); cw = c['ww'] * (W or 0)
    R = sev * (1 + cb + cw)
    if B is None or W is None:
        driver, conf = 'insufficient_data', 0.0
    else:
        driver = driver_class(cb, cw, c)
        rng = rng or np.random.default_rng(0)
        n = beh_inputs['n']; agree = 0
        for _ in range(c['n_draws']):
            Ls = rng.beta(beh_inputs['L'] * n + 0.5, (1 - beh_inputs['L']) * n + 0.5)
            Es = rng.beta(beh_inputs['E'] * n + 0.5, (1 - beh_inputs['E']) * n + 0.5)
            Bs = min(max((c['b_wl'] * Ls + c['b_we'] * Es) / (c['b_wl'] + c['b_we'])
                         - c['b_wl'] / (c['b_wl'] + c['b_we']) * c['gamma_hat'] * excess, 0), 1)
            agree += driver_class(c['wb'] * Bs, cw, c) == driver
        conf = agree / c['n_draws']
    decision = 'escalate' if R >= c['tau'] else 'monitor'
    return dict(B=B, B_adj=Badj, W=W, R=R, driver=driver, driver_confidence=conf, decision=decision, flags=flags)


# ------------------------------------------------------------------ the eight nodes
def build_graph(itsm, wl, rationale_fn, escalation_bus, audit):
    def fetch_behavior_signals(s):
        r = s['risk']
        body, meta = itsm.get('/tickets', dict(assignee=r['assignee'], before=r['opened_at'], limit=10))
        return dict(beh_raw=body, connector={'itsm': meta})

    def fetch_workload_signals(s):
        r = s['risk']
        body, meta = wl.get('/workload', dict(assignee=r['assignee'], at=r['opened_at']))
        return dict(wl_raw=body, connector={'workload': meta})

    def score_behavior(s):
        b = s.get('beh_raw')
        if not b:
            return dict(beh_inputs=None, flags=['itsm_connector_failed'])
        tk = b['tickets']; n = len(tk)
        if n == 0:
            return dict(beh_inputs=dict(n=0, L=0.0, E=0.0))
        L = sum(t['sla_breached'] for t in tk) / n
        if any('reopened' not in t for t in tk):
            E, fl = 0.0, ['reopen_field_missing_imputed_0']
        else:
            E, fl = sum(t['reopened'] for t in tk) / n, []
        return dict(beh_inputs=dict(n=n, L=L, E=E), flags=fl)

    def score_workload(s):
        w = s.get('wl_raw')
        if not w:
            return dict(wl_inputs=None, flags=['workload_connector_failed'])
        if w.get('open_items') is None or w.get('baseline_open') is None:
            return dict(wl_inputs=None, flags=['workload_fields_missing'])
        rho = (w['open_items'] + 1) / (w['baseline_open'] + 1)
        return dict(wl_inputs=dict(rho=rho, O=w.get('offhours_share'), X=w.get('switching_norm') or 0))

    def fuse_and_adjust_risk(s):
        out = compute(s.get('beh_inputs'), s.get('wl_inputs'), s['risk']['severity'],
                      rng=np.random.default_rng(int(hashlib.md5(str(s['risk']['risk_id']).encode()).hexdigest()[:8], 16)))
        t = time.perf_counter()
        text = rationale_fn(dict(severity=s['risk']['severity'], **{k: out[k] for k in ['B', 'W', 'R', 'driver', 'driver_confidence', 'decision']}))
        return dict(B=out['B'], W=out['W'], R=out['R'], driver=out['driver'], driver_confidence=out['driver_confidence'],
                    decision=out['decision'], rationale=text, flags=out['flags'],
                    timings={'llm_or_template': (time.perf_counter() - t) * 1000})

    def route_decision(s):
        return 'escalate_node' if s['decision'] == 'escalate' else 'log_monitor_node'

    def escalate_node(s):
        msg = dict(type='EscalationRequest', risk_id=s['risk']['risk_id'], R=s['R'], driver=s['driver'],
                   driver_confidence=s['driver_confidence'], rationale=s['rationale'],
                   personnel_action_allowed=False, sent_at=time.time())
        escalation_bus.put(msg)
        audit(s, 'escalate')
        return {}

    def log_monitor_node(s):
        audit(s, 'monitor')
        return {}

    g = StateGraph(State)
    for name, fn in [('fetch_behavior_signals', fetch_behavior_signals), ('fetch_workload_signals', fetch_workload_signals),
                     ('score_behavior', score_behavior), ('score_workload', score_workload),
                     ('fuse_and_adjust_risk', fuse_and_adjust_risk), ('escalate_node', escalate_node),
                     ('log_monitor_node', log_monitor_node)]:
        g.add_node(name, timed(name, fn))
    g.add_edge(START, 'fetch_behavior_signals'); g.add_edge(START, 'fetch_workload_signals')
    g.add_edge('fetch_behavior_signals', 'score_behavior'); g.add_edge('fetch_workload_signals', 'score_workload')
    g.add_edge(['score_behavior', 'score_workload'], 'fuse_and_adjust_risk')
    g.add_conditional_edges('fuse_and_adjust_risk', route_decision, ['escalate_node', 'log_monitor_node'])
    g.add_edge('escalate_node', END); g.add_edge('log_monitor_node', END)
    return g.compile()


# ------------------------------------------------------------------ other agents
class RiskIdentificationAgent:
    """Upstream agent: turns newly opened incidents into risk items (severity from priority)."""
    SEV = {1: 0.9, 2: 0.7, 3: 0.5, 4: 0.3}

    def __init__(self, incidents):
        self.incidents = incidents

    def stream(self):
        for r in self.incidents:
            yield dict(type='RiskItem', risk_id=r['ticket'], assignee=r['assignee'], opened_at=r['t0'],
                       severity=self.SEV[int(r['priority'])], category=r['project'], emitted_at=time.time())


class EscalationAgent(threading.Thread):
    """Downstream agent: opens an escalation record that always requires human review;
    personnel-related actions are blocked unless a reviewer explicitly approves them."""

    def __init__(self, bus, db_path):
        super().__init__(daemon=True); self.bus, self.db_path, self.latency = bus, db_path, []

    def run(self):
        con = sqlite3.connect(self.db_path)
        con.execute('CREATE TABLE IF NOT EXISTS escalations(risk_id TEXT, R REAL, driver TEXT, conf REAL, '
                    'requires_human_review INT, personnel_action_allowed INT, rationale TEXT)')
        while True:
            m = self.bus.get()
            if m is None:
                break
            self.latency.append((time.time() - m['sent_at']) * 1000)
            con.execute('INSERT INTO escalations VALUES (?,?,?,?,?,?,?)',
                        (str(m['risk_id']), m['R'], m['driver'], m['driver_confidence'], 1, 0, m['rationale']))
            con.commit()
        con.close()


class Audit:
    def __init__(self, path):
        self.con = sqlite3.connect(path, check_same_thread=False); self.lock = threading.Lock()
        self.con.execute('PRAGMA journal_mode=WAL'); self.con.execute('PRAGMA synchronous=NORMAL')
        self.con.execute('CREATE TABLE IF NOT EXISTS audit(risk_id TEXT, config TEXT, severity REAL, beh_inputs TEXT, '
                         'wl_inputs TEXT, raw_hash TEXT, B REAL, W REAL, R REAL, driver TEXT, conf REAL, decision TEXT, '
                         'route TEXT, flags TEXT, rationale TEXT)')

    def __call__(self, s, route):
        raw = json.dumps([s.get('beh_raw'), s.get('wl_raw')], sort_keys=True, default=str)
        with self.lock:
            self.con.execute('INSERT INTO audit VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (
                str(s['risk']['risk_id']), json.dumps(CONFIG), s['risk']['severity'], json.dumps(s.get('beh_inputs')),
                json.dumps(s.get('wl_inputs')), hashlib.sha256(raw.encode()).hexdigest(), s.get('B'), s.get('W'), s['R'],
                s['driver'], s['driver_confidence'], s['decision'], route, json.dumps(s.get('flags', [])), s['rationale']))
            self.con.commit()


def template_rationale(x):
    """Deterministic fallback rationale (no LLM)."""
    if x['driver'] == 'insufficient_data':
        return (f"Relative risk score {x['R']:.2f} (severity {x['severity']:.2f}); decision: {x['decision']}. "
                "One human-factor channel was unavailable, so no dominant contributor is reported.")
    unc = '' if x['driver_confidence'] >= CONFIG['conf_min'] else \
        f" This attribution is uncertain (stability {x['driver_confidence']:.2f}) and should not be acted on without review."
    return (f"Relative risk score {x['R']:.2f} from severity {x['severity']:.2f}, behavior score {x['B']:.2f} and "
            f"workload score {x['W']:.2f}; decision: {x['decision']}. Dominant modeled contributor: {x['driver']}.{unc}")
