#!/usr/bin/python3
# [Claude] Quality test: MMLU 300 (answer letter, greedy) + GSM8K 60 (worked solution, greedy), thinking off.
# Usage: quality.py URL NAME. Needs DATA_DIR with mmlu300.json (question/choices/answer) and gsm60.json (question/answer);
# sample them yourself from MMLU and GSM8K (we used a fixed random sample). Output: NAME.json in DATA_DIR.
import json,re,sys,time,urllib.request
U,name=sys.argv[1],sys.argv[2]; D=__import__('os').environ.get('DATA_DIR','.')
model=json.load(urllib.request.urlopen(U+'/v1/models',timeout=10))['data'][0]['id']
def ask(m,n):
    b={'model':model,'messages':[{'role':'user','content':m}],'max_tokens':n,'temperature':0,'seed':1,'cache_prompt':False,'chat_template_kwargs':{'enable_thinking':False}}
    r=json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'}),timeout=1800))
    return r['choices'][0]['message'].get('content') or ''
out={'name':name,'mmlu':[],'gsm':[]}; t0=time.time()
for q in json.load(open(D+'/mmlu300.json')):
    p=q['question']+'\n'+'\n'.join(f'{"ABCD"[i]}) {c}' for i,c in enumerate(q['choices']))+'\nAnswer with only the letter (A, B, C or D).'
    a=ask(p,4); m=re.search(r'[ABCD]',a); out['mmlu'].append({'got':m.group(0) if m else None,'want':'ABCD'[q['answer']],'raw':a})
for q in json.load(open(D+'/gsm60.json')):
    a=ask(q['question']+'\nSolve step by step, briefly. End with a last line "Answer: <number>".',512)
    m=re.findall(r'Answer:\s*\$?(-?[\d,]*\.?\d+)',a); want=q['answer'].split('####')[-1].strip().replace(',','')
    got=m[-1].replace(',','') if m else None
    out['gsm'].append({'got':got,'want':want,'raw':a})
out['s']=round(time.time()-t0)
acc=lambda L:round(100*sum(1 for x in L if x['got'] is not None and (x['got']==x['want'] or (x['got'].replace('.','',1).lstrip('-').isdigit() and x['want'].lstrip('-').replace('.','',1).isdigit() and float(x['got'])==float(x['want']))))/len(L),1)
out['mmlu_acc'],out['gsm_acc']=acc(out['mmlu']),acc(out['gsm'])
json.dump(out,open(f'{D}/{name}.json','w'),ensure_ascii=False,indent=1)
print(json.dumps({k:out[k] for k in ('name','mmlu_acc','gsm_acc','s')}),flush=True)
