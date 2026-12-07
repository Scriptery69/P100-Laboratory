# [Claude] 2026-11-25: real production test on a full context: ~128k+ tokens of real source code (the Scream-P100 engine) as
# history, then three tasks branched from the same context: new code, editing an existing function, an essay in Romanian;
# R times each. Sampling = production (no temperature sent: the server applies the model card + presence_penalty 0).
# Measures: context read (t/s), time to first token, generation (t/s), plus quality checks.
# The prompts are intentionally in Romanian (the lab's working language). In English the tasks are:
#   cod (code)     - write a new C++ function p100_moe_stats(...) that copies the job counts from the GPU and prints them per type
#   editare (edit) - rewrite p100_moe_mode exactly as is, adding an early return when njobs_cap <= 0; output the whole function
#   eseu (essay)   - ~500 words in Romanian on how the engine splits the model across cards, handles MoE experts and P100 trade-offs
# Usage: SCREAM_SRC=/path/to/Scream-P100/engine/src python3 realtest.py URL_V1 NAME [CONTEXT_TOKENS] [R]
#   -> real-NAME.jsonl + real-NAME.out.txt (the answers). The edit check expects the patched p100_moe.cu (contains claude_any).
import json, os, re, sys, time, urllib.request
from pathlib import Path

H = Path(__file__).resolve().parent
URL, NAME = sys.argv[1], sys.argv[2]
TARGET = int(sys.argv[3]) if len(sys.argv) > 3 else 128000
R = int(sys.argv[4]) if len(sys.argv) > 4 else 2
SRC = Path(os.environ.get('SCREAM_SRC', 'Scream-P100/engine/src'))
ORDER = ['p100_moe.cu', 'engine.hpp', 'engine_impl.hpp', 'kernels.hpp', 'model.hpp', 'moe.cuh', 'p100_attn.cuh', 'session.cpp', 'batch.cpp',
         'gguf.cpp', 'model.cpp', 'engine_common.cu', 'engine.cu', 'prefill.cu', 'kernels.cu']
CJK = re.compile(r'[⺀-鿿가-힯぀-ヿ＀-￯]')


def context(chars):
    parts, n = [], 0
    for f in ORDER:
        t = (SRC / f).read_text(errors='replace')
        if n + len(t) > chars: t = t[:max(0, chars - n)]
        parts.append(f'===== FIȘIER: engine/src/{f} =====\n{t}\n'); n += len(t)
        if n >= chars: break
    return ''.join(parts)


def stream(messages, cap):
    b = {'model': 'x', 'messages': messages, 'max_tokens': cap, 'stream': True, 'stream_options': {'include_usage': True},
         'chat_template_kwargs': json.loads(os.environ.get('REALTEST_KWARGS', '{"enable_thinking": false}'))}  # [Claude] Inkling: {"reasoning_effort": "none"}
    r = urllib.request.Request(URL + '/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    t0 = time.time(); tf = None; out = []; u = {}
    with urllib.request.urlopen(r, timeout=3600) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith('data:') or line == 'data: [DONE]': continue
            d = json.loads(line[5:])
            if d.get('usage'): u = d['usage']
            for c in d.get('choices', []):
                x = (c.get('delta') or {}).get('content')
                if x:
                    if tf is None: tf = time.time()
                    out.append(x)
    t1 = time.time(); ct = u.get('completion_tokens', 0)
    return ''.join(out), u.get('prompt_tokens', 0), ct, (tf or t1) - t0, ((ct - 1) / (t1 - tf) if tf and t1 > tf and ct > 1 else 0)


TASKS = {
    'cod': ('Pe baza codului de mai sus (engine/src/p100_moe.cu), scrie o funcție C++ nouă `void p100_moe_stats(const BigJob* jobs, const int* njobs, '
            'int njobs_cap, FILE* f)` care copiază numărul de joburi de pe GPU, apoi scrie în f câte joburi are fiecare tip și totalul. '
            'Doar codul, cu comentarii scurte.', 900),
    'editare': ('Rescrie integral funcția `p100_moe_mode` din engine/src/p100_moe.cu exact ca acum, dar adaugă la începutul ei o verificare: '
                'dacă `njobs_cap <= 0` funcția se întoarce imediat. Nu schimba nimic altceva. Scrie doar funcția completă, într-un bloc de cod.', 1200),
    'eseu': ('Scrie în limba română un eseu de aproximativ 500 de cuvinte despre arhitectura acestui motor de inferență: cum împarte modelul '
             'pe plăci, cum tratează experții MoE și ce compromisuri face pentru plăcile P100. Fără cod.', 1100),
}


def check(task, a):
    if task == 'editare':
        return {'are_functia': 'p100_moe_mode' in a, 'are_verificarea': bool(re.search(r'njobs_cap\s*<=\s*0', a)),
                'pastreaza_corpul': 'claude_any' in a and 'p100_moe_mode' in a}
    if task == 'cod':
        return {'are_functia': 'p100_moe_stats' in a, 'cudaMemcpy': 'cudaMemcpy' in a}
    return {'cjk': len(CJK.findall(a)), 'cuvinte': len(a.split())}


ctx = context(int(TARGET * 3.4))
sys_msg = {'role': 'system', 'content': 'Ești un asistent de programare. Utilizatorul lucrează pe codul de mai jos.'}
hist = [sys_msg, {'role': 'user', 'content': 'Iată codul sursă al motorului meu de inferență. Citește-l; urmează întrebări.\n\n' + ctx},
        {'role': 'assistant', 'content': 'Am citit codul. Ce vrei să fac?'}]
log = open(H / f'real-{NAME}.jsonl', 'a'); txt = open(H / f'real-{NAME}.out.txt', 'a')
a, pt, ct, ttf, g = stream(hist + [{'role': 'user', 'content': 'Confirmă într-o propoziție că ai citit codul.'}], 40)
rec = {'name': NAME, 'faza': 'citire', 'context': pt, 'secunde': round(ttf, 1), 'citire_tps': round(pt / ttf, 1) if ttf else 0}
print(json.dumps(rec, ensure_ascii=False), flush=True); log.write(json.dumps(rec, ensure_ascii=False) + '\n')
for rep in range(R):
    for task, (q, cap) in TASKS.items():
        a, pt, ct, ttf, g = stream(hist + [{'role': 'user', 'content': q}], cap)
        rec = {'name': NAME, 'faza': task, 'rep': rep, 'context': pt, 'tokeni': ct, 'primul_token_s': round(ttf, 2), 'gen_tps': round(g, 1),
               **check(task, a)}
        print(json.dumps(rec, ensure_ascii=False), flush=True); log.write(json.dumps(rec, ensure_ascii=False) + '\n'); log.flush()
        txt.write(f'\n===== {NAME} {task} rep {rep} =====\n{a}\n'); txt.flush()
