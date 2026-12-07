#!/bin/bash
# [Claude] 2026-12-04: sweep of MTP draft length (--spec K) x lookup (--lookup L) for Qwen4 on the split engine (4 cards).
# Usage: PROFILE=profile.json STRATA_DIR=/path/to/strata-server ./sweep.sh
#   PROFILE    a Strata engine profile like configs/qwen4-opt.json (must contain --spec and --lookup in "args")
#   STRATA_DIR checkout of the Strata Python server with its .venv
#   CFGS       space-separated "K L" pairs or K_L_ENV=VAL,ENV=VAL triples (default below)
# Stop your production model first: the sweep needs all four GPUs. Each config runs tune.py once (results in tune.jsonl).
H=$(cd "$(dirname "$0")" && pwd)
: "${PROFILE:?set PROFILE}" "${STRATA_DIR:?set STRATA_DIR}"
PORT=${PORT:-8097}; UNIT=llm-sweep
trap 'systemctl --user stop $UNIT 2>/dev/null' EXIT
for cfg in ${CFGS:-"4_15" "3_15" "5_15" "6_15" "4_0" "4_8" "4_24" "6_24"}; do
  IFS=_ read -r K L E <<< "$cfg"; XE="${XENV:-} ${E//,/ }"; TG="${TAG:-}${E:+-${E//[=,]/}}"
  python3 -c "
import json; p=json.load(open('$PROFILE')); a=p['args']; a[a.index('--spec')+1]='$K'; a[a.index('--lookup')+1]='$L'
p['env'].update(dict(kv.split('=',1) for kv in '$XE'.split())); p['log']='$PWD/eng-k$K-l$L$TG.log'
json.dump(p,open('$PWD/prof.json','w'),indent=1)"
  systemd-run --user --unit=$UNIT --collect -p StandardOutput=truncate:$PWD/srv.out -p StandardError=truncate:$PWD/srv.out \
     --working-directory=$STRATA_DIR $STRATA_DIR/.venv/bin/python -m serve.server --engine strata --config $PWD/prof.json \
     --host 127.0.0.1 --port $PORT >/dev/null
  for i in $(seq 60); do curl -sf -m2 127.0.0.1:$PORT/health >/dev/null && break; sleep 5; done
  timeout 1200 python3 "$H/tune.py" "k$K-l$L$TG" http://127.0.0.1:$PORT/v1
  systemctl --user stop $UNIT; sleep 4
done
