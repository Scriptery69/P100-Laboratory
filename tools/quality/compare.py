#!/usr/bin/python3
# [Claude] Compares production with the clean reference engine: accuracy, answer agreement, where they differ.
# Usage: compare.py PROD.json REF.json  (outputs of quality.py)
import json, sys
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
for k,n in (('mmlu','MMLU 300'),('gsm','GSM8K 60')):
    A,B=a[k],b[k]; same=sum(x['got']==y['got'] for x,y in zip(A,B))
    onlyA=sum(x['got']==x['want'] and y['got']!=y['want'] for x,y in zip(A,B)); onlyB=sum(y['got']==y['want'] and x['got']!=x['want'] for x,y in zip(A,B))
    print(f"{n}: production {a[k+'_acc']}%  reference {b[k+'_acc']}%  same answer {same}/{len(A)}  only production right {onlyA}, only reference {onlyB}")
print(f"time: production {a['s']} s, reference {b['s']} s")
