# [Claude] 2026-12-06: prompt-read (prefill) speed ("citire" = reading): one long unique prompt (nonce at the start => no
# prefix-cache hit), max_tokens 1. Filler text: the Python sources of this repository, repeated.
# Usage: citire.py URL_V1 APPROX_TOKENS -> JSON {prompt_tokens, sec, tps}
import glob, json, os, random, sys, time, urllib.request
U, N = sys.argv[1], int(sys.argv[2])
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
src = ''.join(open(f, errors='ignore').read() for f in sorted(glob.glob(R + '/**/*.py', recursive=True)))
txt = ''
while len(txt) < N * 3.2: txt += src
txt = f'ID {random.random()} {time.time()}\n' + txt[:int(N * 3.2)] + '\n\nSummarize in 3 words.'
b = {'model': 'x', 'messages': [{'role': 'user', 'content': txt}], 'max_tokens': 1, 'temperature': 0, 'stream': True,
     'stream_options': {'include_usage': True}, 'reasoning_effort': 'none'}
t0 = time.time(); u = {}; tf = None
for l in urllib.request.urlopen(urllib.request.Request(U + '/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=3600):
    if not l.startswith(b'data: {'): continue
    d = json.loads(l[6:]); u = d.get('usage') or u
    if tf is None and any((c.get('delta') or {}).get('content') or (c.get('delta') or {}).get('reasoning_content') for c in d.get('choices') or []): tf = time.time()
t = (tf or time.time()) - t0; p = u.get('prompt_tokens', 0)
print(json.dumps({'prompt_tokens': p, 'sec': round(t, 2), 'tps': round(p / t, 1)}))
