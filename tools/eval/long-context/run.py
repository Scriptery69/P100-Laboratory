# [Claude] 2026-12-04: long-context production test, one conversation: task 1 at ~512k, grading, then task 2 at ~1M.
# Usage: python run.py NAME URL   -> rez-NAME.json ("rez" = results) + console lines. Measures prompt read (time to first token),
# generation speed, and grades the answers with hidden tests inside a bwrap sandbox (no network, no home, 60 s CPU, 4 GB).
# Result keys: citire_s = read seconds, scriere_s = write seconds, scor = score (0/1).
import json, os, re, subprocess, sys, time, urllib.request
NAME, URL = sys.argv[1], sys.argv[2].rstrip('/')
H = os.path.dirname(os.path.abspath(__file__))
MAXT = 16000
BW = ['bwrap', '--ro-bind', '/', '/', '--tmpfs', '/home', '--tmpfs', '/tmp', '--tmpfs', '/run', '--tmpfs', '/mnt', '--dev', '/dev', '--proc', '/proc',
      '--unshare-all', '--die-with-parent', 'prlimit', '--as=4000000000', '--cpu=60', 'python3', '-I', '-']
OK_LEDGER = '''
def reconcile(entries):
    seen = {}
    for e in entries:
        if e["id"] not in seen or e["ts"] > seen[e["id"]]["ts"]:
            seen[e["id"]] = e
    bal = {}
    for e in seen.values():
        sign = 1 if e["kind"] == "credit" else -1
        bal[e["account"]] = bal.get(e["account"], 0) + sign * e["amount_cents"]
    return {a: b for a, b in sorted(bal.items()) if b != 0}
'''
T1 = '''
E = [dict(id="a", account="x", amount_cents=500, kind="credit", ts=1), dict(id="a", account="x", amount_cents=700, kind="credit", ts=5),
     dict(id="a", account="x", amount_cents=900, kind="credit", ts=3), dict(id="b", account="y", amount_cents=300, kind="debit", ts=2),
     dict(id="c", account="z", amount_cents=100, kind="credit", ts=1), dict(id="d", account="z", amount_cents=100, kind="debit", ts=1),
     dict(id="e", account="w", amount_cents=50, kind="debit", ts=9), dict(id="e", account="w", amount_cents=80, kind="debit", ts=10)]
r = reconcile(E)
assert r == {"w": -80, "x": 700, "y": -300}, r
assert list(r) == ["w", "x", "y"]
assert reconcile([]) == {}
'''
T2 = OK_LEDGER + '''
E = [dict(id="1", account="beta", amount_cents=250, kind="debit", ts=1), dict(id="2", account="alfa", amount_cents=100, kind="debit", ts=1),
     dict(id="3", account="gama", amount_cents=400, kind="credit", ts=1), dict(id="1", account="beta", amount_cents=230, kind="debit", ts=4)]
p = plan_payments(E, 100, 10)
assert p == [(10, "alfa", 100), (10, "beta", 100), (11, "beta", 100), (12, "beta", 30)], p
assert plan_payments(E, 1000, 3) == [(3, "alfa", 100), (3, "beta", 230)]
assert plan_payments([dict(id="z", account="q", amount_cents=5, kind="credit", ts=1)], 10, 0) == []
try:
    plan_payments(E, 0, 1); raise SystemExit("no ValueError")
except ValueError: pass
'''

def post(msgs):
    b = dict(model='x', messages=msgs, max_tokens=MAXT, temperature=1.0, top_p=0.95, top_k=20, stream=True, stream_options={'include_usage': True})
    t0 = time.time(); t1 = None; c = th = ''; u = {}; fin = None
    r = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=14400) as f:
        for l in f:
            if not l.startswith(b'data: {'): continue
            d = json.loads(l[6:]); u = d.get('usage') or u
            for ch in d.get('choices', []):
                x = ch.get('delta') or {}; fin = ch.get('finish_reason') or fin
                if t1 is None and (x.get('content') or x.get('reasoning_content')): t1 = time.time()
                c += x.get('content') or ''; th += x.get('reasoning_content') or ''
    te = time.time()
    if '</think>' in c: th, c = c.rsplit('</think>', 1)
    ot = u.get('completion_tokens', 0)
    return dict(text=c, think_len=len(th), ptok=u.get('prompt_tokens', 0), otok=ot, citire_s=round((t1 or te) - t0, 1),
                scriere_s=round(te - (t1 or t0), 1), tps=round(ot / max(te - (t1 or t0), 1e-9), 1), fin=fin)

def check(text, tests, prefix=''):
    m = re.findall(r'```(?:python|py)?\s*\n(.*?)```', text, re.S)
    if not m: return 0, 'no code block'
    try: x = subprocess.run(BW, input=prefix + max(m, key=len) + '\n' + tests + '\nprint("PASSED_OK")', text=True, capture_output=True, timeout=90)
    except subprocess.TimeoutExpired: return 0, 'timeout'
    return (1, 'ok') if x.stdout.rstrip().endswith('PASSED_OK') else (0, x.stderr.strip()[-300:])

out = {'name': NAME, 'start': time.strftime('%F %T')}
u1 = open(os.path.join(H, 'p1.txt')).read(); u2 = open(os.path.join(H, 'p2.txt')).read()
msgs = [{'role': 'user', 'content': u1}]
r1 = post(msgs); r1['scor'], r1['info'] = check(r1['text'], T1)
out['s1'] = r1
print(f"{NAME} task 1: {r1['ptok']} prompt tok, read {r1['citire_s']} s ({r1['ptok']/max(r1['citire_s'],1e-9):.0f} t/s), "
      f"wrote {r1['otok']} tok at {r1['tps']} t/s, score {r1['scor']} ({r1['info'][:80]})", flush=True)
json.dump(out, open(os.path.join(H, f'rez-{NAME}.json'), 'w'), ensure_ascii=False, indent=1)
msgs += [{'role': 'assistant', 'content': r1['text']}, {'role': 'user', 'content': u2}]
r2 = post(msgs); r2['scor'], r2['info'] = check(r2['text'], T2, prefix=OK_LEDGER)
out['s2'] = r2; out['end'] = time.strftime('%F %T')
print(f"{NAME} task 2: {r2['ptok']} prompt tok, read {r2['citire_s']} s, wrote {r2['otok']} tok at {r2['tps']} t/s, "
      f"score {r2['scor']} ({r2['info'][:80]})", flush=True)
json.dump(out, open(os.path.join(H, f'rez-{NAME}.json'), 'w'), ensure_ascii=False, indent=1)
