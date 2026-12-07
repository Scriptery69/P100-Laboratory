#!/bin/bash
# [Claude] 2026-12-06: A/B of stock clocks vs core overclock, per model.  Usage: ab.sh MODEL...
# For each model and mode (stock, oc): set the clocks while the cards are idle, start the model, run a greedy check
# (temperature 0, saved for byte comparison), tune.py (generation) and citire.py at 16k and 64k (prompt read).
# Results: ab-results.jsonl + greedy-MODEL-MODE.json.
# Hooks you must provide (your own launcher):
#   START_CMD  "START_CMD MODEL" starts MODEL and blocks until healthy; "START_CMD stop" stops everything
#   PORT_CMD   "PORT_CMD MODEL" prints the model's HTTP port
#   GREEDY_CMD "GREEDY_CMD URL OUT.json" writes greedy answers to a few fixed prompts
#   OC_CLOCK   core clock for the oc mode (default 1556); stock is 1328. Memory stays at 715 MHz.
#   LOCKED     path of the watchdog lock file; the A/B aborts if it exists (default ~/.local/state/gpu-watchdog/LOCKED)
# The overclock itself (raising the clock ceiling) is NOT done here; nvidia-smi -ac only selects a clock the vBIOS allows.
H=$(cd "$(dirname "$0")" && pwd)
: "${START_CMD:?set START_CMD}" "${PORT_CMD:?set PORT_CMD}" "${GREEDY_CMD:?set GREEDY_CMD}"
OC_CLOCK=${OC_CLOCK:-1556}; LOCKED=${LOCKED:-$HOME/.local/state/gpu-watchdog/LOCKED}
set_mode(){  # $1 = stock|oc ; cards must be idle
  for g in 0 1 2 3; do
    if [ "$1" = oc ]; then sudo -n nvidia-smi -i $g -ac 715,$OC_CLOCK >/dev/null
    else sudo -n nvidia-smi -i $g -ac 715,1328 >/dev/null; fi
  done; }
for M in "$@"; do
  PORT=$($PORT_CMD "$M")
  for MD in stock oc; do
    $START_CMD stop >/dev/null 2>&1; sleep 5
    [ -e "$LOCKED" ] && { echo "A/B aborted: the watchdog locked the GPUs"; exit 1; }
    set_mode $MD
    $START_CMD "$M" > start-$M-$MD.out 2>&1 || { echo "{\"model\":\"$M\",\"mode\":\"$MD\",\"error\":\"start\"}" >> ab-results.jsonl; continue; }
    U=http://127.0.0.1:$PORT
    $GREEDY_CMD $U greedy-$M-$MD.json
    python3 "$H/tune.py" oc-$M-$MD $U/v1 >/dev/null; tail -1 tune.jsonl > tune-$M-$MD.json
    C16=$(python3 "$H/citire.py" $U/v1 16000 2>/dev/null); C64=$(python3 "$H/citire.py" $U/v1 64000 2>/dev/null); C16=${C16:-null}; C64=${C64:-null}
    [ -s tune-$M-$MD.json ] || echo null > tune-$M-$MD.json
    G=$(cmp -s greedy-$M-stock.json greedy-$M-$MD.json && echo identical || echo DIFFERENT)
    echo "{\"model\":\"$M\",\"mode\":\"$MD\",\"tune\":$(cat tune-$M-$MD.json),\"read16k\":$C16,\"read64k\":$C64,\"greedy_vs_stock\":\"$G\"}" | tee -a ab-results.jsonl
  done
done
$START_CMD stop >/dev/null 2>&1; set_mode stock
