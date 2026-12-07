# [Claude] 2026-12-07: N simultaneous requests against an OpenAI-compatible endpoint. Usage: conc.py URL_V1 MODEL N [max_tokens]
# Measures: total generated tokens / wall time (aggregate) and per stream (tokens / latency). Temperature 0.
# Prompts are kept in Romanian, as measured. In English: an O(1) LRUCache class with pytest tests; a long explanation of
# speculative decoding; refactor the given Python file (CONC_SRC, default orchestrator.py); an rsync incremental backup script
# with 7-day rotation; a CLI argument parser for a log tool with tests; the architecture of a 1-leader/3-worker agent system.
import json, os, sys, time, threading, urllib.request
url, model, n = sys.argv[1].rstrip('/'), sys.argv[2], int(sys.argv[3]); mt = int(sys.argv[4]) if len(sys.argv) > 4 else 600
cod = open(os.environ.get('CONC_SRC', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'orchestrator.py'))).read()
P = [
  "Scrie în Python o clasă LRUCache cu get/put O(1), cu docstring-uri și teste pytest.",
  "Explică pe larg, în română, cum funcționează un motor de inferență LLM cu decodare speculativă.",
  "Refactorizează codul de mai jos: împarte funcțiile lungi, adaugă type hints, păstrează comportamentul. Răspunde doar cu codul complet.\n\n" + cod,
  "Scrie un script bash care face backup incremental cu rsync și rotește arhivele pe 7 zile, cu comentarii.",
  "Scrie în Python un parser de argumente CLI pentru un utilitar de loguri (filtre după nivel, interval de timp, regex), cu teste.",
  "Descrie arhitectura unui sistem multi-agent cu un orchestrator și 3 muncitori pentru dezvoltare software, cu pași concreți.",
]
res = [None]*n
def run(i):
    body = {"model": model, "messages": [{"role": "user", "content": P[i % len(P)]}], "max_tokens": mt, "temperature": 0}
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
        u = r.get("usage", {}); res[i] = (time.time() - t0, u.get("completion_tokens", 0), u.get("prompt_tokens", 0))
    except Exception as e:
        res[i] = (time.time() - t0, 0, 0); print("eroare", i, e, file=sys.stderr)
t0 = time.time(); th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
[t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
tok = sum(r[1] for r in res)
print(json.dumps({"n": n, "wall": round(wall, 1), "tok": tok, "agregat_tps": round(tok / wall, 1),
                  "pe_flux_tps": [round(r[1] / r[0], 1) if r[0] else 0 for r in res], "prompt": [r[2] for r in res]}))
