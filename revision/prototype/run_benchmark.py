"""E5 - end-to-end benchmark of the prototype on replayed real incidents (UCI test period).

python run_benchmark.py --n 2000 --out ../out/e5_prototype.json
"""
import argparse, json, os, sys, time, queue, sqlite3, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mock_services as MS
import abw_graph as G

ap = argparse.ArgumentParser()
ap.add_argument('--feat', default='../out/uci_feat.pkl')
ap.add_argument('--n', type=int, default=2000)
ap.add_argument('--out', default='../out/e5_prototype.json')
args = ap.parse_args()

tmp = tempfile.mkdtemp(); db = os.path.join(tmp, 'replay.db'); MS.build_db(args.feat, db)
f = pd.read_pickle(args.feat).sort_values('t0').reset_index(drop=True)
test = f.iloc[int(0.6 * len(f)):].sample(args.n, random_state=0).sort_values('t0')
incidents = [dict(ticket=r.ticket, assignee=r.assignee, t0=str(r.t0), priority=r.priority, project=r.project)
             for r in test.itertuples()]


def reference(r):
    beh = dict(n=int(r.nhist), L=float(r.L), E=float(r.E)) if r.nhist > 0 else dict(n=0, L=0.0, E=0.0)
    wl = None if pd.isna(r.rho) else dict(rho=float(r.rho), O=None if pd.isna(r.O) else float(r.O), X=float(r.X))
    return beh, wl


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else None


results = {}
port = 18000
for rate in [0.0, 0.05, 0.20]:
    for conc in ([1, 8] if rate == 0.0 else [8]):
        port += 2
        fp = MS.FaultPlan(rate, seed=int(rate * 100) + conc, timeout_s=G.CONFIG['timeout_s'])
        s1 = MS.start(db, port, 'itsm', fp); s2 = MS.start(db, port + 1, 'workload', fp)
        bus = queue.Queue(); esc_db = os.path.join(tmp, f'esc_{rate}_{conc}.db')
        agent = G.EscalationAgent(bus, esc_db); agent.start()
        audit_db = os.path.join(tmp, f'audit_{rate}_{conc}.db'); audit = G.Audit(audit_db)
        graph = G.build_graph(G.Connector(f'http://127.0.0.1:{port}'), G.Connector(f'http://127.0.0.1:{port + 1}'),
                              G.template_rationale, bus, audit)
        upstream = G.RiskIdentificationAgent(incidents)
        recs = []

        def one(risk):
            t = time.perf_counter(); st = graph.invoke({'risk': risk, 'flags': [], 'timings': {}, 'connector': {}})
            st['e2e_ms'] = (time.perf_counter() - t) * 1000; st['handoff_ms'] = (time.time() - risk['emitted_at']) * 1000
            return st
        t0 = time.perf_counter()
        if conc == 1:
            recs = [one(r) for r in upstream.stream()]
        else:
            with ThreadPoolExecutor(conc) as ex:
                recs = list(ex.map(one, upstream.stream()))
        wall = time.perf_counter() - t0
        bus.put(None); agent.join(); s1.shutdown(); s2.shutdown()
        # agreement with the fault-free deterministic reference computed offline from the same log
        agree_dec = agree_drv = 0; nodes = {}
        for st, r in zip(recs, test.itertuples()):
            beh, wl = reference(r)
            ref = G.compute(beh, wl, G.RiskIdentificationAgent.SEV[int(r.priority)])
            agree_dec += ref['decision'] == st['decision']; agree_drv += ref['driver'] == st['driver']
            for k, v in st['timings'].items():
                nodes.setdefault(k, []).append(v)
        e2e = [s['e2e_ms'] for s in recs]
        con_fail = sum(1 for s in recs for c in s['connector'].values() if not c['ok'])
        retries = sum(c['tries'] - 1 for s in recs for c in s['connector'].values())
        flags = pd.Series([fl for s in recs for fl in s['flags']]).value_counts().to_dict()
        # audit replay: recompute every logged decision from logged inputs + config
        con = sqlite3.connect(audit_db); rows = con.execute('SELECT risk_id, severity, beh_inputs, wl_inputs, R, driver, decision FROM audit').fetchall()
        import hashlib
        exact = 0
        for rid, sev, bi, wi, R, drv, dec in rows:
            rr = G.compute(json.loads(bi), json.loads(wi), sev,
                           rng=np.random.default_rng(int(hashlib.md5(str(rid).encode()).hexdigest()[:8], 16)))
            exact += (abs(rr['R'] - R) < 1e-12) and rr['driver'] == drv and rr['decision'] == dec
        n_esc = sqlite3.connect(esc_db).execute('SELECT COUNT(*), SUM(requires_human_review), SUM(personnel_action_allowed) FROM escalations').fetchone()
        results[f'fault{rate}_conc{conc}'] = dict(
            n=len(recs), concurrency=conc, fault_rate=rate, wall_s=wall, throughput_per_s=len(recs) / wall,
            e2e_ms_p50=pct(e2e, 50), e2e_ms_p95=pct(e2e, 95), e2e_ms_max=float(max(e2e)),
            node_ms_p50={k: pct(v, 50) for k, v in nodes.items()}, node_ms_p95={k: pct(v, 95) for k, v in nodes.items()},
            connector_calls=2 * len(recs), connector_failures_after_retry=con_fail, retries=retries, flags=flags,
            decision_agreement_with_reference=agree_dec / len(recs), driver_agreement_with_reference=agree_drv / len(recs),
            insufficient_data_share=float(np.mean([s['driver'] == 'insufficient_data' for s in recs])),
            uncertain_share=float(np.mean([(s['driver'] not in ('insufficient_data',)) and s['driver_confidence'] < 0.8 for s in recs])),
            audit_rows=len(rows), audit_exact_replay=exact / max(len(rows), 1),
            escalations=n_esc[0], escalations_requiring_review=n_esc[1], personnel_actions_auto_allowed=n_esc[2],
            escalation_bus_latency_ms_p50=pct(agent.latency, 50), escalation_bus_latency_ms_p95=pct(agent.latency, 95))
        print(rate, conc, json.dumps({k: v for k, v in results[f'fault{rate}_conc{conc}'].items() if not isinstance(v, dict)}, default=float), flush=True)

# overhead: the same scoring as a plain function call on in-memory inputs (no graph, no HTTP)
t = time.perf_counter()
for r in test.itertuples():
    beh, wl = reference(r); G.compute(beh, wl, G.RiskIdentificationAgent.SEV[int(r.priority)])
results['plain_function_ms_per_item'] = (time.perf_counter() - t) * 1000 / len(test)
results['config'] = G.CONFIG
json.dump(results, open(args.out, 'w'), indent=1, default=float)
