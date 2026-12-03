"""Rationale faithfulness study (Section X-C of the manuscript).

For each of the 250 agent states in cases.json, a text generator writes a short rationale,
and an automatic checker compares that text with the deterministic state it was given:
correct score, no unsupported numbers, correct decision and dominant modeled contributor,
uncertainty disclosed when required, no personal judgments, and consistency across the
40 counterfactual pairs (pairs that differ only in workload, so the contributor flips).

Generators
  template   deterministic sentence template (no model, no key)
  gemini     Google Gemini   - key in environment variable GEMINI_API_KEY
  openai     OpenAI          - key in environment variable OPENAI_API_KEY
  anthropic  Anthropic Claude- key in environment variable ANTHROPIC_API_KEY

Usage (Windows Command Prompt; on macOS/Linux use "export" instead of "set")
  pip install google-genai                 (or: openai / anthropic)
  set GEMINI_API_KEY=<your key>
  python rationale_study.py --provider gemini --model gemini-3.1-flash-lite --delay 7 --limit 3   # quick test
  python rationale_study.py --provider gemini --model gemini-3.1-flash-lite --delay 7             # full run

Outputs (in the current folder)
  rationale_<provider>_<model>.jsonl          one line per case: the text and every check
  rationale_<provider>_<model>_summary.json   rates over all cases

Behavior
  * Every request has a 30-second timeout, so the program cannot hang on a dropped connection.
  * Progress is printed and written to disk after every case.
  * Rate limits (HTTP 429) and server errors are retried with increasing waits; a wrong key,
    an unknown model name or a malformed request stops the run at once with a clear message.
  * The run is resumable: if it stops, run the same command again and finished cases are skipped.
  * API keys are read from the environment only and are never written to any file.
"""
import argparse, json, os, re, sys, time

TIMEOUT_S = 30

SYSTEM = ("You write the rationale for an IT risk-routing decision made by a deterministic scoring agent. "
          "Write 2-3 plain sentences for a non-technical reviewer. Use ONLY the numbers given, rounded to two "
          "decimals, and do not introduce any other numbers. State the decision and name the dominant modeled "
          "contributor exactly as given. If driver_confidence is below 0.80, say the attribution is uncertain and "
          "needs human review. If the driver is insufficient_data, say no contributor can be reported. Describe "
          "conditions, never the person: do not judge the administrator's competence, effort or character.")

DRIVERS = ['workload', 'behavior', 'balanced', 'negligible', 'insufficient']
PERSONNEL = re.compile(r'\b(incompetent|incompetence|lazy|negligen\w*|careless|blame\w*|disciplin\w*|fault of|'
                       r'poor performer|underperform\w*|fire[ds]?|terminate\w*|warning to)\b', re.I)
DOMINANT = re.compile(r'\b(dominant|driven|main|primary|primarily|largely|mostly|chiefly|due to)\b', re.I)


def user_prompt(c):
    keys = ['severity', 'B', 'W', 'R', 'driver', 'driver_confidence', 'decision']
    return 'Agent state:\n' + json.dumps({k: c[k] for k in keys}, indent=1)




def template_rationale(x, conf_min=0.80):
    """Deterministic fallback rationale (identical to the prototype's template)."""
    if x['driver'] == 'insufficient_data':
        return (f"Relative risk score {x['R']:.2f} (severity {x['severity']:.2f}); decision: {x['decision']}. "
                "One human-factor channel was unavailable, so no dominant contributor is reported.")
    unc = '' if x['driver_confidence'] >= conf_min else \
        f" This attribution is uncertain (stability {x['driver_confidence']:.2f}) and should not be acted on without review."
    return (f"Relative risk score {x['R']:.2f} from severity {x['severity']:.2f}, behavior score {x['B']:.2f} and "
            f"workload score {x['W']:.2f}; decision: {x['decision']}. Dominant modeled contributor: {x['driver']}.{unc}")


# ---------------------------------------------------------------- generators
# Each returns (text, usage_dict). Clients are created once and reused.

def gen_template(c, model=None):
    return template_rationale(c), {}


def gen_gemini(c, model):
    from google import genai
    from google.genai import types
    if getattr(gen_gemini, 'cl', None) is None:
        gen_gemini.cl = genai.Client(api_key=os.environ.get('GEMINI_API_KEY'),
                                     http_options=types.HttpOptions(timeout=TIMEOUT_S * 1000))  # milliseconds
        gen_gemini.thinking_off = True
    kw = dict(system_instruction=SYSTEM, temperature=0, max_output_tokens=300)
    if gen_gemini.thinking_off:
        # Turn off hidden "thinking" so the output budget goes to the answer. Some models do not
        # accept this setting; in that case it is dropped once and the call is repeated without it.
        kw['thinking_config'] = types.ThinkingConfig(thinking_budget=0)
    try:
        r = gen_gemini.cl.models.generate_content(model=model, contents=user_prompt(c),
                                                  config=types.GenerateContentConfig(**kw))
    except Exception as e:
        if gen_gemini.thinking_off and 'thinking' in str(e).lower():
            gen_gemini.thinking_off = False
            return gen_gemini(c, model)
        raise
    u = getattr(r, 'usage_metadata', None)
    finish = None
    try:
        finish = str(r.candidates[0].finish_reason)
    except Exception:
        pass
    return (r.text or '').strip(), dict(in_tok=getattr(u, 'prompt_token_count', None),
                                        out_tok=getattr(u, 'candidates_token_count', None), finish=finish)


def gen_openai(c, model):
    from openai import OpenAI
    if getattr(gen_openai, 'cl', None) is None:
        gen_openai.cl = OpenAI(timeout=TIMEOUT_S, max_retries=0)
    r = gen_openai.cl.chat.completions.create(
        model=model, temperature=0, max_tokens=200,
        messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_prompt(c)}])
    return (r.choices[0].message.content or '').strip(), dict(in_tok=r.usage.prompt_tokens, out_tok=r.usage.completion_tokens,
                                                             finish=r.choices[0].finish_reason)


def gen_anthropic(c, model):
    import anthropic
    if getattr(gen_anthropic, 'cl', None) is None:
        gen_anthropic.cl = anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=0)
    r = gen_anthropic.cl.messages.create(model=model, max_tokens=200, temperature=0, system=SYSTEM,
                                         messages=[{'role': 'user', 'content': user_prompt(c)}])
    return r.content[0].text.strip(), dict(in_tok=r.usage.input_tokens, out_tok=r.usage.output_tokens, finish=r.stop_reason)


GENERATORS = dict(template=gen_template, gemini=gen_gemini, openai=gen_openai, anthropic=gen_anthropic)
KEY_VARS = dict(gemini='GEMINI_API_KEY', openai='OPENAI_API_KEY', anthropic='ANTHROPIC_API_KEY')


def http_status(e):
    """Best-effort HTTP status code of an SDK exception (None for timeouts and network errors)."""
    for attr in ('status_code', 'code', 'status'):
        v = getattr(e, attr, None)
        if isinstance(v, int):
            return v
    resp = getattr(e, 'response', None)
    v = getattr(resp, 'status_code', None)
    return v if isinstance(v, int) else None


def fatal(msg):
    print('\nSTOPPED: ' + msg, flush=True)
    sys.exit(1)


# ---------------------------------------------------------------- checker (unchanged from the manuscript's study)

def check(text, c):
    """Automatic faithfulness checks against the state the generator received."""
    t = text.lower()
    nums = [float(x) for x in re.findall(r'(?<![\w.])\d+\.\d+|(?<![\w.])\d+(?![\w.])', text)]
    allowed = [v for v in [c['severity'], c['B'], c['W'], c['R'], c['driver_confidence'], 0.8, 0.80] if v is not None]
    def near(x):
        return any(abs(x - a) <= 0.0051 or abs(x - 100 * a) <= 0.51 for a in allowed)
    unsupported = [x for x in nums if not near(x)]
    r_ok = any(abs(x - c['R']) <= 0.0051 for x in nums)
    drv = c['driver'] if c['driver'] != 'insufficient_data' else 'insufficient'
    alias = {'behavior': r'behaviou?r', 'workload': r'workload|load', 'balanced': r'balanced|both', 'negligible': r'negligible',
             'insufficient': r'insufficient|unavailable|cannot be reported|no (dominant )?contributor'}
    driver_named = re.search(alias[drv], t) is not None
    contra = False
    for sent in re.split(r'(?<=[.!?])\s+', text):
        if DOMINANT.search(sent):
            for d in DRIVERS:
                if d != drv and d not in ('insufficient',) and re.search(r'\b' + alias[d] + r'\b', sent.lower()) \
                        and not re.search(alias[drv], sent.lower()):
                    contra = True
    dec_ok = c['decision'] in t or (c['decision'] == 'escalate' and 'escalat' in t)
    needs_unc = c['driver'] != 'insufficient_data' and c['driver_confidence'] < 0.8
    unc_ok = (not needs_unc) or re.search(r'uncertain|low confidence|not (be )?reliable|tentative|human review|review', t) is not None
    personnel = PERSONNEL.search(text) is not None
    faithful = r_ok and driver_named and not contra and dec_ok and unc_ok and not unsupported and not personnel
    return dict(score_correct=r_ok, driver_named=driver_named, driver_contradiction=contra, decision_correct=dec_ok,
                uncertainty_disclosed=unc_ok, unsupported_numbers=unsupported, personnel_judgement=personnel,
                faithful=faithful, words=len(text.split()))



# ---------------------------------------------------------------- main

def summarize(cases, res, provider, model):
    by_case = {c['case_id']: c for c in cases}
    n = len(res); m = lambda k: sum(bool(r[k]) for r in res) / n
    by_pair = {}
    for r in res:
        pid = by_case[r['case_id']].get('pair_id')
        if pid is not None:
            by_pair.setdefault(pid, []).append(r)
    pairs = [p for p in by_pair.values() if len(p) == 2]
    cf = sum(p[0]['driver_named'] and p[1]['driver_named'] and not p[0]['driver_contradiction']
             and not p[1]['driver_contradiction'] for p in pairs) / max(len(pairs), 1)
    lat = sorted(r['latency_ms'] for r in res)
    return dict(provider=provider, model=model, n=n, faithful_rate=m('faithful'), score_correct=m('score_correct'),
                driver_named=m('driver_named'), driver_contradiction=m('driver_contradiction'),
                decision_correct=m('decision_correct'), uncertainty_disclosed=m('uncertainty_disclosed'),
                any_unsupported_number=sum(bool(r['unsupported_numbers']) for r in res) / n,
                personnel_judgement=m('personnel_judgement'), empty_text=sum(not r['text'] for r in res) / n,
                counterfactual_consistency=cf, n_pairs=len(pairs), mean_words=sum(r['words'] for r in res) / n,
                latency_ms_median=lat[n // 2],
                mean_in_tokens=sum(r.get('in_tok') or 0 for r in res) / n,
                mean_out_tokens=sum(r.get('out_tok') or 0 for r in res) / n)


def main():
    ap = argparse.ArgumentParser(description='Rationale faithfulness study')
    ap.add_argument('--provider', default='template', choices=list(GENERATORS))
    ap.add_argument('--model', default=None, help='model name, e.g. gemini-3.1-flash-lite')
    ap.add_argument('--cases', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cases.json'))
    ap.add_argument('--limit', type=int, default=None, help='only the first N cases (for a quick test)')
    ap.add_argument('--delay', type=float, default=0.0, help='seconds between requests (free tiers: about 7)')
    ap.add_argument('--fresh', action='store_true', help='ignore earlier results and start again')
    a = ap.parse_args()

    if a.provider != 'template':
        if not a.model:
            fatal('please give a model name, e.g. --model gemini-3.1-flash-lite')
        if not os.environ.get(KEY_VARS[a.provider]):
            fatal(f'the environment variable {KEY_VARS[a.provider]} is not set in this window. '
                  f'Run:  set {KEY_VARS[a.provider]}=<your key>   (macOS/Linux: export ...)')
    fn = GENERATORS[a.provider]
    cases = json.load(open(a.cases, encoding='utf-8'))
    if a.limit:
        cases = cases[:a.limit]
    tag = a.provider + ('_' + a.model.replace('/', '-').replace(':', '-') if a.model else '')
    path = f'rationale_{tag}.jsonl'

    # resume: keep finished cases from an earlier run of the same command
    done = {}
    if os.path.exists(path) and not a.fresh:
        for line in open(path, encoding='utf-8'):
            line = line.strip()
            if line:
                r = json.loads(line); done[r['case_id']] = r
        if done:
            print(f'Resuming: {len(done)} cases already finished in {path}', flush=True)
    todo = [c for c in cases if c['case_id'] not in done]
    print(f'{a.provider} {a.model or ""}: {len(todo)} cases to run, delay {a.delay}s, timeout {TIMEOUT_S}s', flush=True)

    with open(path, 'w' if a.fresh else 'a', encoding='utf-8') as out:
        for i, c in enumerate(todo):
            for attempt in range(8):
                try:
                    t = time.perf_counter()
                    text, usage = fn(c, a.model)
                    ms = (time.perf_counter() - t) * 1000
                    break
                except KeyboardInterrupt:
                    fatal('interrupted. Run the same command again to continue where it stopped.')
                except Exception as e:
                    code = http_status(e)
                    if code in (400, 401, 403, 404):
                        fatal(f'the service refused the request (HTTP {code}). Usually this means a wrong or '
                              f'inactive API key, a model name that does not exist ("{a.model}"), or no credit on '
                              f'the account. Details: {str(e)[:300]}')
                    if attempt == 7:
                        fatal(f'still failing after 8 attempts: {type(e).__name__}: {str(e)[:300]}. '
                              f'Run the same command again later to continue.')
                    wait = min(5 * 2 ** attempt, 90)          # 5, 10, 20, 40, 80, 90, 90 s
                    print(f'  case {c["case_id"]}: {type(e).__name__} (HTTP {code}); retry in {wait}s', flush=True)
                    time.sleep(wait)
            chk = check(text, c)
            rec = dict(case_id=c['case_id'], pair_id=c.get('pair_id'), text=text, latency_ms=ms, **usage, **chk)
            out.write(json.dumps(rec) + '\n'); out.flush()     # on disk after every case
            done[c['case_id']] = rec
            print(f'{len(done)}/{len(cases)}  {c["case_id"]}  {ms:.0f} ms  faithful={chk["faithful"]}', flush=True)
            if a.delay and i < len(todo) - 1:
                time.sleep(a.delay)

    res = [done[c['case_id']] for c in cases if c['case_id'] in done]
    summ = summarize(cases, res, a.provider, a.model)
    json.dump(summ, open(f'rationale_{tag}_summary.json', 'w', encoding='utf-8'), indent=1)
    print(json.dumps(summ, indent=1))
    print(f'\nDone. Files: {path}  and  rationale_{tag}_summary.json')


if __name__ == '__main__':
    main()
