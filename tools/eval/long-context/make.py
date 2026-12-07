# [Claude] 2026-12-04: builds the prompts of the long-context production test (~512k, then ~1M, same conversation).
# Corpus: real source code (we used a llama.cpp checkout). Part 1 hides ledger.py (with a bug), part 2 hides scheduler.py
# (to implement; it depends on ledger.py from part 1). Writes p1.txt and p2.txt (the user messages).
# Usage: CORPUS_DIR=/path/to/llama.cpp python make.py [chars_per_token=3.9]
# File order: files.txt next to this script (one relative path per line) if present, else every source file under CORPUS_DIR, sorted.
# NOTE: the measured runs used a Romanian version of the hidden modules and task text; this is a faithful English translation.
import os, sys
R = float(sys.argv[1]) if len(sys.argv) > 1 else 3.9
SRC = os.path.join(os.environ.get('CORPUS_DIR', 'llama.cpp'), '')
H = os.path.dirname(os.path.abspath(__file__))
FL = os.path.join(H, 'files.txt')
if os.path.exists(FL):
    files = [l.strip() for l in open(FL) if l.strip()]
else:
    EXT = ('.c', '.cpp', '.h', '.hpp', '.cu', '.cuh', '.py', '.md', '.txt', '.cmake', '.sh', '.js', '.ts', '.swift', '.m', '.metal', '.comp', '.glsl')
    files = sorted(os.path.relpath(os.path.join(d, f), SRC) for d, _, fs in os.walk(SRC) if '/.git' not in d for f in fs if f.endswith(EXT))
T1, T2 = 492_000, 475_000          # target tokens of code in each part

LEDGER = '''"""ledger.py - payment ledger reconciliation (internal module, used by scheduler.py)."""


def reconcile(entries):
    """Reconcile the ledger entries.

    entries: list of dicts {"id": str, "account": str, "amount_cents": int, "kind": "debit" | "credit", "ts": int}
    Rules:
      1. If several entries share the same "id", keep ONLY the one with the LARGEST "ts" (the latest correction).
      2. Account balance = sum of credits - sum of debits (in cents).
      3. Accounts whose final balance is 0 do not appear in the result.
      4. Result: dict account -> balance, keys in alphabetical order.
    """
    seen = {}
    for e in entries:
        if e["id"] not in seen or e["ts"] < seen[e["id"]]["ts"]:
            seen[e["id"]] = e
    bal = {}
    for e in seen.values():
        sign = 1 if e["kind"] == "credit" else -1
        bal[e["account"]] = bal.get(e["account"], 0) + sign * e["amount_cents"]
    return {a: b for a, b in sorted(bal.items()) if b != 0}
'''

SCHED = '''"""scheduler.py - payment planning for accounts in the red."""
from ledger import reconcile


def plan_payments(entries, max_per_day_cents, today):
    """For every account with a NEGATIVE balance after reconcile(entries) (from ledger.py), plan daily instalments that bring it to 0.

    - The amount owed (absolute value of the balance) is split into instalments of at most max_per_day_cents, all equal to
      max_per_day_cents except the last one (the remainder).
    - Every account starts on day `today` (int) and pays one instalment per day, on consecutive days; accounts are independent
      (several accounts may pay on the same day).
    - Result: list of tuples (day, account, amount_cents), sorted by day, then by account.
    - max_per_day_cents <= 0 -> ValueError.
    """
    raise NotImplementedError
'''

def block(path, text): return f'### FILE: {path}\n```\n{text}\n```\n\n'

def part(start, target, secret_path, secret, at):
    out, n, i, placed = [], 0, start, False
    lim = target * R
    while i < len(files) and n < lim:
        if not placed and n >= lim * at:
            b = block(secret_path, secret); out.append(b); n += len(b); placed = True
        f = files[i]; i += 1
        try: t = open(SRC + f, errors='replace').read()
        except OSError: continue
        if len(t) > 400_000: continue
        b = block(f, t); out.append(b); n += len(b)
    return ''.join(out), i

c1, nxt = part(0, T1, 'tools/payments/ledger.py', LEDGER, 0.45)
c2, _ = part(nxt, T2, 'tools/payments/scheduler.py', SCHED, 0.60)
U1 = ('Below is the source code of our project (every file starts with "### FILE: path").\n\n' + c1 +
      '\n\nTASK 1. The project contains the Python module tools/payments/ledger.py. The function reconcile does not do what its '
      'docstring says. Find the mistake and write the corrected, complete reconcile function in a single ```python``` block. '
      'Also say briefly what the mistake was.')
U2 = ('Here are the remaining files of the project (same format).\n\n' + c2 +
      '\n\nTASK 2. Implement the function plan_payments in tools/payments/scheduler.py, exactly as its docstring says. It uses '
      'reconcile from ledger.py (the one corrected in task 1). Write only the plan_payments function in a single ```python``` block '
      '(plus the imports it needs, except reconcile, which will already be available).')
open(os.path.join(H, 'p1.txt'), 'w').write(U1); open(os.path.join(H, 'p2.txt'), 'w').write(U2)
print(f'p1 {len(U1):,} characters, p2 {len(U2):,} characters, files used {nxt} + {_ - nxt}')
