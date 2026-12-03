"""Read-only mock ITSM and workload services that replay a real public ticket log.

Two HTTP services (stdlib, threaded) back the agent's connectors:
  ITSM      GET /tickets?assignee=..&before=ISO&limit=10   -> resolved-ticket history
  Workload  GET /workload?assignee=..&at=ISO               -> load snapshot
Fault injection (per request, seeded): timeout (sleeps past the client timeout),
HTTP 503, or a response with fields removed. Data come from the UCI log prepared by
realdata.py; nothing is synthetic except the injected faults.
"""
import json, threading, time, random, sqlite3
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np
import pandas as pd


class FaultPlan:
    def __init__(self, rate=0.0, seed=0, timeout_s=1.0):
        self.rate, self.rng, self.timeout_s, self.lock = rate, random.Random(seed), timeout_s, threading.Lock()

    def draw(self):
        with self.lock:
            if self.rng.random() >= self.rate:
                return None
            return self.rng.choice(['timeout', 'http503', 'partial'])


def build_db(feat_pkl, db_path):
    f = pd.read_pickle(feat_pkl)
    con = sqlite3.connect(db_path)
    t = f[['ticket', 'assignee', 't0', 't1', 'breach', 'reopened', 'priority', 'project']].copy()
    t['t0'] = t.t0.astype(str); t['t1'] = t.t1.astype(str)
    t.to_sql('tickets', con, if_exists='replace', index=False)
    w = f[['ticket', 'assignee', 't0', 'open', 'rho', 'O', 'X']].copy()
    w['baseline'] = (w['open'] + 1) / w['rho'] - 1
    w['t0'] = w.t0.astype(str)
    w.to_sql('workload', con, if_exists='replace', index=False)
    con.execute('CREATE INDEX IF NOT EXISTS ix_t ON tickets(assignee, t1)')
    con.execute('CREATE INDEX IF NOT EXISTS ix_w ON workload(assignee, t0)')
    con.commit(); con.close()


def make_handler(db_path, kind, faults):
    local = threading.local()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _con(self):
            if not hasattr(local, 'con'):
                local.con = sqlite3.connect(db_path, check_same_thread=False)
            return local.con

        def do_GET(self):
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            fault = faults.draw()
            if fault == 'timeout':
                time.sleep(faults.timeout_s * 1.5)
            if fault == 'http503':
                self.send_response(503); self.end_headers(); return
            con = self._con()
            if kind == 'itsm':
                rows = con.execute('SELECT ticket, t1, breach, reopened, priority FROM tickets '
                                   'WHERE assignee=? AND t1<? ORDER BY t1 DESC LIMIT ?',
                                   (q['assignee'], q['before'], int(q.get('limit', 10)))).fetchall()
                body = {'assignee': q['assignee'], 'tickets': [
                    dict(ticket=r[0], resolved_at=r[1], sla_breached=int(r[2]), reopened=int(r[3]), priority=int(r[4]))
                    for r in rows]}
                if fault == 'partial':
                    for tk in body['tickets']:
                        tk.pop('reopened', None)
            else:
                r = con.execute('SELECT open, baseline, O, X FROM workload WHERE assignee=? AND t0<=? '
                                'ORDER BY t0 DESC LIMIT 1', (q['assignee'], q['at'])).fetchone()
                body = {'assignee': q['assignee']}
                if r:
                    body.update(open_items=r[0], baseline_open=None if r[1] != r[1] else r[1],
                                offhours_share=None if r[2] != r[2] else r[2], switching_norm=r[3])
                if fault == 'partial':
                    body.pop('offhours_share', None); body.pop('baseline_open', None)
            data = json.dumps(body).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
    return H


def start(db_path, port, kind, faults):
    srv = ThreadingHTTPServer(('127.0.0.1', port), make_handler(db_path, kind, faults))
    srv.handle_error = lambda *a: None          # client gave up on an injected timeout
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    return srv
