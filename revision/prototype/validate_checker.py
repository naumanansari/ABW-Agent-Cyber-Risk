"""Sensitivity of the faithfulness checker (Section X-C): corrupt correct template rationales
in four ways and report the share of corruptions the checker detects. Writes checker_validation.json."""
import json, re
from rationale_study import check, gen_template

cases = json.load(open('cases.json'))
SWAP = {'behavior': 'workload', 'workload': 'behavior', 'balanced': 'behavior'}
det = {k: [] for k in ['wrong_number', 'wrong_driver', 'personnel', 'missing_uncertainty']}
for c in cases:
    t, _ = gen_template(c)
    r = f"{c['R']:.2f}"
    bad = t.replace(f"score {r}", f"score {c['R'] + 0.17:.2f}", 1)            # misreported score
    k = check(bad, c); det['wrong_number'].append(not k['faithful'])
    if c['driver'] in SWAP:                                                     # wrong contributor named
        bad = t.replace(f"contributor: {c['driver']}", f"contributor: {SWAP[c['driver']]}")
        k = check(bad, c); det['wrong_driver'].append(not k['faithful'])
    bad = t + " The administrator appears careless."                            # personal judgment
    k = check(bad, c); det['personnel'].append(not k['faithful'])
    if c['driver'] != 'insufficient_data' and c['driver_confidence'] < 0.8:     # uncertainty dropped
        bad = re.sub(r" This attribution is uncertain.*$", "", t)
        k = check(bad, c); det['missing_uncertainty'].append(not k['faithful'])
res = {k: [round(sum(v) / len(v), 3), len(v)] for k, v in det.items()}
json.dump(res, open('checker_validation.json', 'w')); print(res)
