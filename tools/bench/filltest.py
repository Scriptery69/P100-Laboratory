# [Claude] 2026-11-19: fills the context step by step (one growing conversation, the prefix is reused) and measures, at each
# step, the read speed of the new text and the generation speed. Real text (wikitext-2), a "needle" at the start checked at the end.
# Usage: filltest.py URL TARGET_TOKENS [STEP_TOKENS] -> one JSON line per step (also appended to filltest.jsonl)
# Needs WIKITEXT_DIR pointing at wikitext-2-raw (wiki.train.raw, wiki.valid.raw). Speeds come from llama-server-style `timings`.
import json, os, sys, time, urllib.request
url, target = sys.argv[1], int(sys.argv[2]); step = int(sys.argv[3]) if len(sys.argv) > 3 else 65536
W = os.environ.get('WIKITEXT_DIR', 'wikitext-2-raw')
txt = open(os.path.join(W, 'wiki.train.raw')).read() + open(os.path.join(W, 'wiki.valid.raw')).read()
CH = int(step * 4.1)   # ~4.1 characters/token on wikitext (corrected from usage after the first step)
log = open('filltest.jsonl', 'a')
msgs = [{'role': 'system', 'content': 'You are reading a long collection of encyclopedia articles. Remember this: the vault code is ORANGE-4721-KAPPA.'}]
pos, ntok, i = 0, 0, 0
def ask(q, n):
    body = {'model': 'x', 'messages': msgs + [{'role': 'user', 'content': q}], 'max_tokens': n, 'temperature': 0,
            'chat_template_kwargs': {'enable_thinking': False}}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(),
                                                                {'Content-Type': 'application/json'}), timeout=14400))
    return r, time.time() - t
while ntok < target:
    i += 1
    part = txt[pos:pos + CH]; pos += CH
    if not part: break
    q = f'Article batch {i}:\n{part}\n\nIn about 120 words, summarize what batch {i} was about.'
    r, dt = ask(q, 200)
    u = r.get('usage', {}); a = r['choices'][0]['message']['content']
    pt, ct = u.get('prompt_tokens', 0), u.get('completion_tokens', 0)
    tim = r.get('timings') or {}
    rec = {'step': i, 'context': pt + ct, 'new_tokens': pt - ntok, 's': round(dt, 1), 'gen_tokens': ct,
           'read_tps': round(tim['prompt_per_second'], 1) if 'prompt_per_second' in tim else None,
           'gen_tps': round(tim['predicted_per_second'], 1) if 'predicted_per_second' in tim else None}
    print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
    if i == 1 and pt: CH = int(CH * step / pt)
    ntok = pt + ct
    msgs += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}]
r, dt = ask('What is the vault code from the system message? Reply with the code only.', 20)
a = r['choices'][0]['message']['content']
rec = {'needle_at': r.get('usage', {}).get('prompt_tokens'), 'answer': a.strip(), 'ok': 'ORANGE-4721-KAPPA' in a, 's': round(dt, 1)}
print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n')
