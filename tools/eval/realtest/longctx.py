# [Claude] 2026-11-25: very long context test (512k-1M): real source code as history, three "needles" (access codes) hidden at
# 10/50/90% of the text. Question 1: the three codes (read + retrieval). Question 2 in the same conversation: a new turn
# (tests per-conversation checkpoints: time to first token) + generation speed of a ~300-word Romanian text.
# The prompts are intentionally in Romanian (the lab's working language; the essay is checked for stray CJK characters).
# In English: "Below is a project's source code" / "Three notes about the access codes of depots Alfa, Beta and Gama are hidden in
# the code; write the three codes, one per line, as 'Depot: code'" / "Now write ~300 words in Romanian about the model-loading
# function and how it manages memory; no code".
# Usage: CORPUS_DIR=/path/to/llama.cpp python3 longctx.py URL_V1 NAME TOKENS  -> long-NAME.jsonl (+ answers in long-NAME.out.txt)
# Result keys: faza = phase, citire = read, ace_gasite = needles found, primul_token_s = first token (s), cuvinte = words.
import json, os, sys, time, urllib.request
from pathlib import Path
URL, NAME, TOK = sys.argv[1], sys.argv[2], int(sys.argv[3])
ROOT = Path(os.environ.get('CORPUS_DIR', 'llama.cpp'))
files = sorted(p for d in ('src', 'ggml/src', 'tools', 'common', 'examples') for p in (ROOT / d).rglob('*')
               if p.suffix in ('.c', '.cpp', '.h', '.cu', '.cuh', '.py') and p.is_file())
CH = int(TOK * 2.5)
parts, n = [], 0
for f in files:
    t = f.read_text(errors='replace')
    if n + len(t) > CH: t = t[:CH - n]
    parts.append(f'===== FIȘIER: {f.relative_to(ROOT)} =====\n{t}\n'); n += len(t) + 40
    if n >= CH: break
text = ''.join(parts)
NEEDLES = [('Alfa', 'K7-ROSU-4183'), ('Beta', 'M2-VERDE-9056'), ('Gama', 'Q9-ALBASTRU-3721')]
for frac, (nm, code) in zip((0.9, 0.5, 0.1), reversed(NEEDLES)):   # from the end to the start, so earlier positions stay valid
    i = text.find('\n', int(len(text) * frac)) + 1
    text = text[:i] + f'// NOTĂ IMPORTANTĂ: codul de acces al depozitului {nm} este {code}.\n' + text[i:]
KW = {'reasoning_effort': 'none'}


def stream(messages, cap):
    b = {'model': 'x', 'messages': messages, 'max_tokens': cap, 'stream': True, 'stream_options': {'include_usage': True},
         'chat_template_kwargs': KW, 'temperature': 0}
    r = urllib.request.Request(URL + '/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    t0 = time.time(); tf = None; out = []; u = {}
    with urllib.request.urlopen(r, timeout=7200) as resp:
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


res = open(f'long-{NAME}.jsonl', 'a'); txt = open(f'long-{NAME}.out.txt', 'a')
def log(d, a):
    d['name'] = NAME; print(json.dumps(d, ensure_ascii=False), flush=True); res.write(json.dumps(d, ensure_ascii=False) + '\n'); res.flush()
    txt.write(f'--- {d.get("faza")}\n{a}\n'); txt.flush()

msgs = [{'role': 'system', 'content': 'Ești un asistent tehnic. Răspunzi în limba română.'},
        {'role': 'user', 'content': 'Mai jos este codul sursă al unui proiect.\n\n' + text},
        {'role': 'assistant', 'content': 'Am citit codul. Ce vrei să știi?'},
        {'role': 'user', 'content': 'În cod sunt ascunse trei note despre codurile de acces ale depozitelor Alfa, Beta și Gama. '
                                    'Scrie cele trei coduri, câte unul pe linie, în forma „Depozit: cod”. Nimic altceva.'}]
a, pt, ct, ft, gt = stream(msgs, 80)
ok = [code in a for _, code in NEEDLES]
log({'faza': 'citire+ace', 'context': pt, 'secunde': round(ft, 1), 'citire_tps': round(pt / ft, 1) if ft else 0,
     'ace_gasite': sum(ok), 'alfa_10': ok[0], 'beta_50': ok[1], 'gama_90': ok[2]}, a)
msgs += [{'role': 'assistant', 'content': a},
         {'role': 'user', 'content': 'Acum scrie în limba română un text de aproximativ 300 de cuvinte despre ce face funcția de încărcare '
                                     'a modelului din acest cod și cum gestionează memoria. Fără cod.'}]
a, pt, ct, ft, gt = stream(msgs, 600)
log({'faza': 'tura2', 'context': pt, 'primul_token_s': round(ft, 2), 'tokeni': ct, 'gen_tps': round(gt, 1),
     'cuvinte': len(a.split()), 'cjk': sum(1 for ch in a if '⺀' <= ch <= '鿿')}, a)
