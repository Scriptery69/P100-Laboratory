# [Claude] 2026-12-07: runs the items.json battery against an OpenAI-compatible server (streaming), grades automatically,
# appends to rez.jsonl ("rez" = results). Coding items are executed with their hidden tests (t_c1.py / t_c2.py) in a temp dir.
# Run it only in a sandbox you trust: model-written code is executed.
# Utilizare: python3 run.py ETICHETA URL [id1,id2,...]
import json, re, subprocess, sys, tempfile, time, urllib.request
from fractions import Fraction
from pathlib import Path
D = Path(__file__).resolve().parent
tag, U = sys.argv[1], sys.argv[2].rstrip('/')
only = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None
items = [i for i in json.load(open(D / 'items.json')) if not only or i['id'] in only]


def ask(it):
    b = {'model': 'default', 'messages': [{'role': 'user', 'content': it['prompt']}], 'max_tokens': it['max_tokens'],
         'temperature': 0.6, 'top_p': 0.95, 'stream': True, 'stream_options': {'include_usage': True},
         'enable_thinking': True, 'chat_template_kwargs': {'enable_thinking': True}}
    req = urllib.request.Request(U + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    t0 = time.time(); ttft = None; content = []; reasoning = []; usage = {}; chunks = 0; finish = None
    with urllib.request.urlopen(req, timeout=4 * 3600) as r:
        for line in r:
            line = line.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'): continue
            d = line[5:].strip()
            if d == '[DONE]': break
            try: j = json.loads(d)
            except Exception: continue
            if j.get('usage'): usage = j['usage']
            for ch in j.get('choices') or []:
                dl = ch.get('delta') or {}
                c = dl.get('content') or ''; rc = dl.get('reasoning_content') or dl.get('reasoning') or ''
                if (c or rc) and ttft is None: ttft = time.time() - t0
                if c or rc: chunks += 1
                content.append(c); reasoning.append(rc)
                finish = ch.get('finish_reason') or finish
    tot = time.time() - t0
    return ''.join(content), ''.join(reasoning), usage, chunks, ttft or tot, tot, finish


def final(text):
    text = re.sub(r'(?s)<think>.*?</think>', '', text)
    m = re.findall(r'ANSWER\s*:\s*\**\s*(.+)', text)
    return (m[-1] if m else '').strip().strip('`*. ')


def norm_names(s):
    return [x.strip().lower() for x in re.split(r'[,;]|\band\b', s) if x.strip()]


def grade(it, text):
    g = it['grade']; a = final(text)
    if g == 'code':
        blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', re.sub(r'(?s)<think>.*?</think>', '', text), re.S)
        if not blocks: return a, '0/?', False
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'sol.py'; p.write_text(blocks[-1])
            try:
                o = subprocess.run([sys.executable, '-I', str(D / it['test']), str(p)], capture_output=True, text=True, timeout=60, cwd=td).stdout.strip()
            except subprocess.TimeoutExpired:
                o = '0/timeout'
        s = o.splitlines()[-1] if o else '0/err'
        try: k, n = map(int, s.split('/')); okk = k == n
        except Exception: okk = False
        return '(cod)', s, okk
    if g == 'set': return a, a, sorted(norm_names(a)) == sorted(norm_names(it['want']))
    if g == 'seq': return a, a, norm_names(a) == norm_names(it['want'])
    if g == 'int':
        m = re.findall(r'-?\d[\d,]*', a); return a, a, bool(m) and m[-1].replace(',', '') == it['want']
    if g == 'frac':
        try: return a, a, Fraction(re.findall(r'-?\d+\s*/\s*\d+|-?\d*\.\d+|-?\d+', a)[0].replace(' ', '')) == Fraction(it['want'])
        except Exception: return a, a, False
    if g == 'triple':
        nums = re.findall(r'\d+', a); return a, a, nums[:3] == re.findall(r'\d+', it['want'])
    if g == 'pair':
        nums = re.findall(r'\d+', a); w = re.findall(r'\d+', it['want'])
        return a, a, nums[:2] == w
    return a, a, False


out = open(D / 'rez.jsonl', 'a')
for it in items:
    try:
        c, rc, us, chunks, ttft, tot, fin = ask(it)
        err = None
    except Exception as e:
        c, rc, us, chunks, ttft, tot, fin, err = '', '', {}, 0, 0, 0, None, repr(e)[:300]
    ntok = us.get('completion_tokens') or chunks
    a, score, ok = grade(it, c) if not err else ('', 'error', False)
    gen_t = max(tot - ttft, 1e-6)
    rec = dict(tag=tag, id=it['id'], kind=it['kind'], ok=ok, got=a[:80], score=score, want=it['want'], tokens=ntok,
               prompt_tokens=us.get('prompt_tokens'), ttft=round(ttft, 1), s=round(tot, 1), tps=round(ntok / gen_t, 1),
               finish=fin, err=err, t=time.strftime('%H:%M:%S'), tail=(c[-300:] if c else rc[-300:]))
    out.write(json.dumps(rec, ensure_ascii=False) + '\n'); out.flush()
    print(f"{tag:14} {it['id']:18} ok={ok!s:5} {score!s:24} tok={ntok:6} ttft={ttft:6.1f}s tot={tot:6.1f}s tps={rec['tps']:6.1f} fin={fin} {err or ''}", flush=True)
