# [Claude] 2026-12-04: tuning benchmark (used for every `tune.py` number in docs/): 5 realistic requests, 700 tokens each,
# temperature 0.6, seed 7, thinking off. Usage: python tune.py NAME [URL_V1]  -> one JSON line in tune.jsonl
# (generation t/s per request + mean, key "medie" = mean).
# The prompts are kept in Romanian, exactly as measured (the lab works in Romanian). In English they ask for:
#   cod         - an asyncio HTTP server with per-IP token-bucket rate limiting and unittest tests (stdlib only)
#   text        - a long explanation of how an LLM inference engine with speculative decoding works and why it is faster
#   refactor    - add type hints, docstrings and split large functions in the given Python file; output the whole file
#   rationament - two trains (8:15 at 72 km/h, 9:00 at 90 km/h from the opposite end, 400 km): when/where they meet, show steps
#   json        - a valid JSON file with 25 fictional products (id, name, category, price, stock, tags)
# The refactor source was a ~150-line Python script of ours; set REFACTOR_SRC to any similar file (default: battery/run.py).
import json, os, sys, time, urllib.request
name = sys.argv[1]; U = sys.argv[2] if len(sys.argv) > 2 else 'http://127.0.0.1:8097/v1'
src = open(os.environ.get('REFACTOR_SRC', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'eval', 'battery', 'run.py'))).read()
P = [('cod', 'Scrie în Python un server HTTP asincron (asyncio, fără biblioteci externe) cu rate limiting per IP (token bucket), cu teste unittest.'),
     ('text', 'Explică pe larg, în română, cum funcționează un motor de inferență LLM cu decodare speculativă și de ce accelerează generarea.'),
     ('refactor', 'Refactorizează codul de mai jos: adaugă type hints, docstring-uri și împarte funcțiile mari. Scrie fișierul complet.\n```python\n' + src + '\n```'),
     ('rationament', 'Un tren pleacă la 8:15 cu 72 km/h, altul la 9:00 din sens opus cu 90 km/h, distanța 400 km. Când și unde se întâlnesc? Arată pașii, apoi verifică.'),
     ('json', 'Generează un fișier JSON cu 25 de produse fictive (id, nume, categorie, preț, stoc, etichete), valid, fără comentarii.')]
def ask(m):
    b = {'model': 'x', 'messages': [{'role': 'user', 'content': m}], 'max_tokens': 700, 'temperature': 0.6, 'top_p': 0.95, 'stream': True,
         'stream_options': {'include_usage': True}, 'reasoning_effort': 'none', 'seed': 7}
    t0 = time.time(); tf = None; u = {}
    for l in urllib.request.urlopen(urllib.request.Request(U + '/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=900):
        if not l.startswith(b'data: {'): continue
        d = json.loads(l[6:]); u = d.get('usage') or u
        for c in d.get('choices') or []:
            x = c.get('delta') or {}
            if tf is None and (x.get('content') or x.get('reasoning_content')): tf = time.time()
    t1 = time.time(); n = u.get('completion_tokens', 0)
    return round((n - 1) / max(t1 - tf, 1e-9), 1), n
ask('Salut')
r = {'name': name}
for k, m in P: r[k] = ask(m)
r['medie'] = round(sum(r[k][0] for k, _ in P) / len(P), 1)
print(json.dumps(r, ensure_ascii=False)); open('tune.jsonl', 'a').write(json.dumps(r, ensure_ascii=False) + '\n')
