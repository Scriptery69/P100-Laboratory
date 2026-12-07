# [Claude] 2026-11-19: reasoning test against public references: GPQA Diamond (198, A-D) and AIME 2025 (30, answer 0-999).
# Thinking on, the server's default sampling parameters (the ones Qwen recommends), 1 attempt per question.
# GPQA prompt format as in openai/simple-evals (choices shuffled with a fixed seed). Resumes where it stopped (rezultate.jsonl).
# Data (not included; GPQA asks not to republish it): date/gpqa_diamond.csv and date/aime2025-{I,II}.jsonl next to this script.
# Optionally waits while a local agent is busy (AGENT_STATUS_URL returning {"activeTurns": n}).
# Usage: intel.py [gpqa|aime|tot(=all)] [URL]
import csv, json, random, re, sys, time, urllib.request
from pathlib import Path
D = Path(__file__).resolve().parent; OUT = D / 'rezultate.jsonl'
which = sys.argv[1] if len(sys.argv) > 1 else 'tot'; U = sys.argv[2] if len(sys.argv) > 2 else 'http://127.0.0.1:8084'


def busy():
    try:
        u = __import__('os').environ.get('AGENT_STATUS_URL')
        return bool(u) and json.load(urllib.request.urlopen(u, timeout=5)).get('activeTurns', 0) > 0
    except Exception:
        return False


def ask(p, n):
    while busy():
        time.sleep(30)
    b = {'model': 'x', 'messages': [{'role': 'user', 'content': p}], 'max_tokens': n, 'cache_prompt': False,
         'chat_template_kwargs': {'enable_thinking': True}}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(U + '/v1/chat/completions', json.dumps(b).encode(),
                                                                {'Content-Type': 'application/json'}), timeout=6 * 3600))
    m = r['choices'][0]['message']
    return m.get('content') or '', r.get('usage', {}).get('completion_tokens'), r['choices'][0].get('finish_reason'), round(time.time() - t)


def items():
    if which in ('gpqa', 'tot'):
        rows = list(csv.DictReader(open(D / 'date/gpqa_diamond.csv', encoding='utf-8')))
        for i, r in enumerate(rows):
            ch = [r['Correct Answer'], r['Incorrect Answer 1'], r['Incorrect Answer 2'], r['Incorrect Answer 3']]
            perm = random.Random(i).sample(range(4), 4); ch = [ch[k].strip() for k in perm]
            want = 'ABCD'[perm.index(0)]
            p = ("Answer the following multiple choice question. The last line of your response should be of the following format: "
                 "'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.\n\n"
                 f"{r['Question'].strip()}\n\nA) {ch[0]}\nB) {ch[1]}\nC) {ch[2]}\nD) {ch[3]}")
            yield f'gpqa-{i}', p, want, 32768
    if which in ('aime', 'tot'):
        for part in ('I', 'II'):
            for i, l in enumerate(open(D / f'date/aime2025-{part}.jsonl')):
                q = json.loads(l)
                yield f'aime-{part}-{i + 1}', q['question'] + '\nPlease reason step by step, and put your final answer within \\boxed{}.', str(int(re.match(r'\d+', q['answer']).group())), 49152


def grade(k, a):
    if k.startswith('gpqa'):
        m = re.findall(r'(?i)Answer\s*[:：]\s*\**\s*\(?([ABCD])\b', a) or re.findall(r'\b([ABCD])\b', a[-200:])
        return m[-1].upper() if m else None
    m = re.findall(r'\\boxed\{\s*([^{}]*)\}', a) or re.findall(r'(?i)answer\s*(?:is)?\s*[:：]?\s*\$?(\d+)', a)
    if not m:
        return None
    d = re.sub(r'[^\d]', '', m[-1].split('^')[0])
    return str(int(d)) if d else None


done = {json.loads(l)['id'] for l in open(OUT)} if OUT.exists() else set()
with open(OUT, 'a') as f:
    for k, p, want, n in items():
        if k in done:
            continue
        try:
            a, nt, fin, s = ask(p, n)
        except Exception as e:
            print(json.dumps({'id': k, 'error': str(e)}), flush=True); time.sleep(60); continue
        got = grade(k, a)
        rec = {'id': k, 'got': got, 'want': want, 'ok': got == want, 'tokens': nt, 'finish': fin, 's': s, 'tail': a[-300:]}
        f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
        print(json.dumps({x: rec[x] for x in ('id', 'got', 'want', 'ok', 'tokens', 's')}), flush=True)

R = [json.loads(l) for l in open(OUT)]
for t in ('gpqa', 'aime'):
    L = [r for r in R if r['id'].startswith(t)]
    if L:
        print(f'{t}: {sum(r["ok"] for r in L)}/{len(L)} = {100 * sum(r["ok"] for r in L) / len(L):.1f}%', flush=True)
