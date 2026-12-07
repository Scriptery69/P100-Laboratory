#!/usr/bin/python3
# [Claude] Fixed 4-request benchmark (code 192 tok, long prompt 128, text 256, edit 400), greedy, thinking off.
# Speeds come from the server's `timings` (llama-server / Strata). Usage: bench.py NAME [URL_V1]
# Prints JSON {request: [gen t/s, prompt t/s]} and saves the texts to NAME.texts.json (for greedy-identity checks).
import json,sys,time,urllib.request
name=sys.argv[1]; U=sys.argv[2] if len(sys.argv)>2 else 'http://127.0.0.1:8087/v1'
model=json.load(urllib.request.urlopen(U+'/models',timeout=5))['data'][0]['id']
def ask(m,cap):
    b={'model':model,'messages':[{'role':'user','content':m}],'max_tokens':cap,'temperature':0,'seed':42,'cache_prompt':False,'chat_template_kwargs':{'enable_thinking':False}}
    return json.load(urllib.request.urlopen(urllib.request.Request(U+'/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'}),timeout=1800))
code='\n'.join(f'def compute_value_{i}(data, factor={i}):\n    """Return the scaled sum of items in data for case {i}."""\n    total = 0\n    for item in data:\n        total += item * factor\n    return total\n' for i in range(25))
P=[('warm','Hi',8),('code','Write a Python merge_intervals function and explain how it works.',192),
   ('long',('A transaction groups writes atomically. Isolation controls concurrent visibility. Indexes accelerate lookups but increase write work.\n'*100)+'\nExplain the tradeoffs in detail.',128),
   ('text','Explain how database transactions and isolation work, with practical examples. Give a detailed answer.',256),
   ('edit',f"Here is a Python file:\n```python\n{code}\n```\nRename every parameter `data` to `values` (also in the body). Output the complete updated file only, no explanation.",400)]
out={'name':name}; texts={}
for t,m,cap in P:
    r=ask(m,cap); tm=r.get('timings',{})
    if t!='warm': out[t]=[round(tm.get('predicted_per_second',0),2),round(tm.get('prompt_per_second',0),1)]
    texts[t]=r['choices'][0]['message'].get('content') or ''
    if t=='edit': out['edit_ok']='values' in (r['choices'][0]['message'].get('content') or '')
json.dump(texts,open(f'{name}.texts.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(out),flush=True)
