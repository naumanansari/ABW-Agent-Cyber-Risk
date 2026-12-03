"""Breakdown of the language-model rationale checks reported in Section X-C.
Reads out/e6/rationale_<provider>_<model>.jsonl (written by prototype/rationale_study.py) and
prototype/cases.json; writes out/e6/llm_breakdown.json.
  pass_all        : passed every automatic check ('faithful')
  no_correct_R    : did not state the relative risk score R' correctly (score check failed)
  no_or_wrong_contributor : did not name the reference contributor (driver check failed)
  severity_as_risk_score  : used the phrase 'risk score' for the severity value, in cases where
                            R' differs from the severity at two decimals
  severity_as_risk_level  : same, with the phrase 'risk level' (reported here for transparency)"""
import json, re, sys
f = sys.argv[1] if len(sys.argv) > 1 else 'out/e6/rationale_gemini_gemini-3.1-flash-lite.jsonl'
cases = {c['case_id']: c for c in json.load(open('prototype/cases.json'))}
rows = [json.loads(l) for l in open(f)]
def sev_as(phrase, r):
    c = cases[r['case_id']]
    if round(c['R'], 2) == round(c['severity'], 2):
        return False
    nums = re.findall(phrase + r'\b[^.]{0,20}?(\d\.\d+)', r['text'].lower())
    return any(abs(float(x) - c['severity']) < 0.006 for x in nums)
n = len(rows)
out = dict(file=f, n=n,
           pass_all=sum(r['faithful'] for r in rows) / n,
           no_correct_R=sum(not r['score_correct'] for r in rows) / n,
           no_or_wrong_contributor=sum((not r['driver_named']) or r['driver_contradiction'] for r in rows) / n,
           severity_as_risk_score=sum(sev_as('risk score', r) for r in rows) / n,
           severity_as_risk_level=sum(sev_as('risk level', r) for r in rows) / n,
           unsupported_number=sum(bool(r['unsupported_numbers']) for r in rows) / n,
           wrong_decision=sum(not r['decision_correct'] for r in rows) / n,
           personal_judgement=sum(r['personnel_judgement'] for r in rows) / n)
json.dump(out, open('out/e6/llm_breakdown.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
