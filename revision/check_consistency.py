"""Consistency check: every key number reported in the manuscript and the response letter is
recomputed from the released result files (revision/out) and searched for in both texts.
Usage (from revision/):  python check_consistency.py MAIN_TEX RESPONSE
RESPONSE is the response letter: the .docx file itself, or a plain-text export of it
(.txt in UTF-8 or Windows-1252, e.g. Word "Save As > Plain Text", or pdftotext output)."""
import json, sys, re, csv, os
from statistics import mean
O = 'out'
J = lambda f: json.load(open(os.path.join(O, f)))
def read_response(path):
    if path.lower().endswith('.docx'):
        import zipfile, html
        xml = zipfile.ZipFile(path).read('word/document.xml').decode('utf-8')
        paras = re.findall(r'<w:p[ >].*?</w:p>', xml, flags=re.S)
        txt = lambda p: ''.join(html.unescape(t) for t in re.findall(r'<w:t(?: [^>]*)?>([^<]*)</w:t>', re.sub(r'<w:(tab|br)/>', '<w:t> </w:t>', p)))
        return '\n'.join(txt(p) for p in paras)
    raw = open(path, 'rb').read()
    for enc in ('utf-8-sig', 'utf-16', 'cp1252'):
        try:
            t = raw.decode(enc)
            if enc != 'utf-16' or raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
                return t
        except UnicodeDecodeError:
            pass
    return raw.decode('utf-8', errors='replace')
if len(sys.argv) < 3:
    sys.exit('Usage (from revision/): python check_consistency.py MAIN_TEX RESPONSE\n'
             'MAIN_TEX: main.tex of the manuscript LaTeX source. RESPONSE: Response_to_Reviewers.docx, or a .txt export of it.')
for _p in sys.argv[1:3]:
    if not os.path.isfile(_p):
        sys.exit('File not found: ' + _p)
tex = open(sys.argv[1], encoding='utf-8').read()
resp = read_response(sys.argv[2])
norm = lambda s: re.sub(r'\s+', ' ', s.replace('$', '').replace('\\%', '%').replace('--', '-').replace('–', '-').replace('−', '-'))
tex_n, resp_n = norm(tex), norm(resp)
uci, men, mx = J('e1_uci.json'), J('final_turn_Ticket_HDService_Service_p75.json'), J('men_turn_extra.json')
semi, sh, e5 = J('e2_semisynth.json')['summary'], J('uci_single_handler.json'), J('e5_prototype.json')
llm = J('e6/rationale_gemini_gemini-3.1-flash-lite_summary.json')
f2 = lambda x: '%.2f' % x; f3 = lambda x: '%.3f' % x; p1 = lambda x: '%.1f%%' % (100 * x)
H = uci['heldout']; MH = men['heldout']
rows = csv.DictReader(open('../data/severity_stratified.csv'))
ss = {}
for r in rows: ss.setdefault(r['seed'], []).append(r)
checks = [
 # (label, expected string, must appear in response too?)
 ('UCI same-severity AUC, agent', f3(H['M4 ABW (fixed weights)']['band_auc']), True),
 ('UCI overall AUC, agent', f3(H['M4 ABW (fixed weights)']['auc']), True),
 ('UCI overall AUC, priority only', f3(H['M1 severity-only']['auc']), True),
 ('UCI gain within severity', f3(H['M4 ABW (fixed weights)']['band_auc'] - 0.5), True),
 ('UCI logistic raw', f3(H['Logistic, raw telemetry']['auc']), True),
 ('UCI spline GAM', f3(H['Spline GAM, raw telemetry']['auc']), True),
 ('UCI tuned GBM', f3(H['GBM tuned (nested time-series CV)']['auc']), True),
 ('UCI fitted behavior share', f2(uci['calibration']['wb_hat']), True),
 ('UCI share CI', '%s-%s' % (f2(uci['calibration']['wb_hat_ci'][0]), f2(uci['calibration']['wb_hat_ci'][1])), True),
 ('UCI leakage (excess)', f3(uci['confounding']['breach']['excess']['coef']), True),
 ('UCI leakage CI', '%s-%s' % (f3(uci['confounding']['breach']['excess']['ci'][0]), f3(uci['confounding']['breach']['excess']['ci'][1])), False),
 ('UCI blocking +pp', '%.1f' % (100 * uci['confounding']['breach']['blocked']['coef']), True),
 ('UCI complexity pp', '%.1f' % (100 * uci['confounding']['breach_with_complexity']['logcx']['coef']), True),
 ('UCI B AUC unblocked', f2(uci['discriminant']['not_blocked']['auc_B']), True),
 ('UCI B AUC blocked', f2(uci['discriminant']['blocked']['auc_B']), True),
 ('UCI single-handler AUC', f3(sh['auc_single']), False),
 ('UCI fairness B novice', f2(uci['fairness']['novice']['mean_B']), False),
 ('UCI fairness B experienced', f2(uci['fairness']['experienced']['mean_B']), False),
 ('UCI fairness flag novice', p1(uci['fairness']['novice']['flag_rate_capacity']), False),
 ('UCI fairness flag experienced', p1(uci['fairness']['experienced']['flag_rate_capacity']), False),
 ('UCI fairness flag ratio', '%.1f times' % (uci['fairness']['novice']['flag_rate_capacity'] / uci['fairness']['experienced']['flag_rate_capacity']), True),
 ('UCI fairness AUC novice', f2(uci['fairness']['novice']['auc_B']), True),
 ('UCI fairness AUC experienced', f2(uci['fairness']['experienced']['auc_B']), True),
 ('UCI fairness adjusted gap', f3(uci['fairness']['B_gap_novice_adjusted']['coef']), False),
 ('Men same-severity AUC, agent', f3(MH['ABW Eq.1 fixed']['band_auc']), True),
 ('Men overall AUC, agent', f3(MH['ABW Eq.1 fixed']['auc']), True),
 ('Men overall AUC, priority', f3(MH['priority only']['auc']), False),
 ('Men logistic raw', f3(MH['Logistic raw components']['auc']), True),
 ('Men spline GAM', f3(MH['Spline GAM (raw)']['auc']), True),
 ('Men tuned GBM', f3(MH['GBM tuned (raw)']['auc']), True),
 ('Men fitted behavior share', f2(men['fitted_behavior_share']), True),
 ('Men L alone', f2(MH['L alone (past lateness)']['auc']), False),
 ('Men W alone', f2(MH['W']['auc']), False),
 ('Men turns analysed', '{:,}'.format(men['n_analysis']), False),
 ('Men manager rho (zeros excluded)', '-' + f2(-men['manager']['excluded']['spearman_B'][0]), True),
 ('Men manager rho (zeros kept)', '-' + f2(-men['manager']['kept']['spearman_B'][0]), True),
 ('Men manager n', '%d rated turns by %d engineers' % (men['manager']['excluded']['n'], men['manager']['excluded']['n_assignees']), False),
 ('Men leakage (pp)', '%.1f points' % (100 * mx['leakage_late_on_excess']['coef']), False),
 ('Men leakage (unit)', f3(mx['leakage_late_on_excess']['coef']), True),
 ('Men fairness B novice/exp', '%s against %s' % (f2(mx['fairness']['novice']['mean_B']), f2(mx['fairness']['experienced']['mean_B'])), False),
 ('Men fairness adjusted gap', f3(mx['fairness']['B_gap_novice_adjusted']['coef']), False),
 ('Men fairness flags', '%d%% against %d%%' % (round(100 * mx['fairness']['novice']['flag_rate_capacity']), round(100 * mx['fairness']['experienced']['flag_rate_capacity'])), False),
 ('Men interaction p', 'p = %.2f' % mx['fairness']['B_x_novice_interaction']['p'], False),
 ('Planted cause, design weights F1', f3(semi['0.0']["('ABW_f1', 'mean')"]), True),
 ('Planted cause, refit 200', f3(semi['0.0']["('calib_additive_200_f1', 'mean')"]), True),
 ('Planted cause, refit all', f3(semi['0.0']["('calib_additive_all_f1', 'mean')"]), True),
 ('Planted cause, GBM (Table S1; response only)', f3(semi['0.0']["('gbm_all_f1', 'mean')"]), 'resp'),
 ('Planted cause, EBM (Table S1; response only)', f3(semi['0.0']["('ebm_all_f1', 'mean')"]), 'resp'),
 ('Synthetic within-band agent', f3(mean(mean(float(r['auc_abw']) for r in v) for v in ss.values())), False),
 ('Synthetic within-band severity', f3(mean(mean(float(r['auc_sev']) for r in v) for v in ss.values())), False),
 ('Prototype throughput seq', '%d items' % round(e5['fault0.0_conc1']['throughput_per_s']), False),
 ('Prototype throughput 8 workers', '%d items' % round(e5['fault0.0_conc8']['throughput_per_s']), False),
 ('Prototype p50 ms', '%.1f ms' % e5['fault0.0_conc1']['e2e_ms_p50'], False),
 ('Prototype escalations', '%d escalations' % e5['fault0.0_conc1']['escalations'], True),
 ('Prototype withheld @20%', p1(e5['fault0.2_conc8']['insufficient_data_share']), True),
]
lb = J('e6/llm_breakdown.json')
checks += [
 ('LLM model', llm['model'], True),
 ('LLM cases', '%d cases' % llm['n'], True),
 ('LLM pass all', p1(lb['pass_all']), True),
 ('LLM no correct R', p1(lb['no_correct_R']), True),
 ('LLM contributor wrong/missing', p1(lb['no_or_wrong_contributor']), True),
 ('LLM severity as risk score', p1(lb['severity_as_risk_score']), True),
 ('LLM counterfactual pairs', 'all %d counterfactual pairs' % llm['n_pairs'], False),
]
# Prototype reruns (Section X-B): ranges over the five rerun files
import glob
rr = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(O, 'e5_reruns', 'e5_prototype_rerun*.json')))]
f20 = [r['fault0.2_conc8'] for r in rr]
rng = lambda vals, fmt: '%s-%s' % (fmt % min(vals), fmt % max(vals))
pct = lambda v: ('%.1f' % (100 * v + 1e-9)).rstrip('0').rstrip('.') if abs(100 * v - round(100 * v)) < 1e-9 else '%.1f' % (100 * v + 1e-9)
nof = [r[k] for r in rr for k in ('fault0.0_conc1', 'fault0.0_conc8')]
same_nofault = all(n[f] == nof[0][f] for n in nof for f in ('insufficient_data_share', 'decision_agreement_with_reference',
                   'driver_agreement_with_reference', 'escalations', 'audit_exact_replay', 'connector_failures_after_retry'))
retry_runs = [r['fault0.0_conc8']['retries'] for r in rr if r['fault0.0_conc8']['retries'] > 0]
checks += [
 ('Prototype reruns: number', '%s reruns' % ['zero', 'one', 'two', 'three', 'four', 'five', 'six'][len(rr)], False),
 ('Prototype reruns: no-fault outcomes equal', 'without faults, all outcomes repeated exactly' if same_nofault else 'NOT EQUAL', False),
 ('Prototype reruns: no-fault retries', 'two retries in each of two runs' if retry_runs == [2, 2] else 'retries %s' % retry_runs, False),
 ('Prototype reruns @20%: failed after retry', rng([c['connector_failures_after_retry'] for c in f20], '%d') + ' requests failed', False),
 ('Prototype reruns @20%: withheld', rng([100 * c['insufficient_data_share'] for c in f20], '%.2f') + '% of items', False),
 ('Prototype reruns @20%: decisions', '%s-%s%%' % (pct(min(c['decision_agreement_with_reference'] for c in f20)), pct(max(c['decision_agreement_with_reference'] for c in f20))), False),
 ('Prototype reruns @20%: contributor', '%s-%s%%' % (pct(min(c['driver_agreement_with_reference'] for c in f20)), pct(max(c['driver_agreement_with_reference'] for c in f20))), False),
 ('Prototype reruns @20%: escalations', rng([c['escalations'] for c in f20], '%d') + ' escalations', False),
]
bad = 0
for lab, s, in_resp in checks:
    t = (norm(s) in tex_n) if in_resp != 'resp' else None
    r = (norm(s) in resp_n) if in_resp else None
    ok = (t is not False) and (r is not False)
    bad += not ok
    print('%-4s %-36s %-26s tex=%s%s' % ('OK' if ok else 'FAIL', lab, s, '-' if t is None else t, '' if r is None else ' resp=%s' % r))
print('\n%d checks, %d failed' % (len(checks), bad))
