# [Claude] 2026-12-07: generates the test battery (logic, attention, math, code); every answer is verified by brute force.
# Item kinds are Romanian labels: logica = logic, atentie = attention, cod = code, greu = hard.
import itertools, json, random
from pathlib import Path
D = Path(__file__).resolve().parent
items = []
FMT = "\n\nThink carefully. End your reply with a final line of the form `ANSWER: <answer>`."

# L1 - knights and knaves (5 people), unique solution verified
names = ['Ana', 'Bogdan', 'Cristi', 'Dana', 'Emil']
def st(v):
    A, B, C, D_, E = v
    return [
        B != E,                      # Ana: "Bogdan and Emil are of different types."
        (not A) or (not C),          # Bogdan: "At least one of Ana and Cristi is a knave."
        sum(v) == 2,                 # Cristi: "Exactly two of us five are knights."
        A == C,                      # Dana: "Ana and Cristi are the same type."
        (not D_) or B,               # Emil: "Dana is a knave or Bogdan is a knight (or both)."
    ]
sols = [v for v in itertools.product([True, False], repeat=5) if all(s == x for s, x in zip(st(v), v))]
assert len(sols) == 1, sols
ans = ','.join(n for n, x in zip(names, sols[0]) if x)
items.append(dict(id='L1-logica', kind='scurt', max_tokens=12000, want=ans, grade='set',
    prompt="On an island, knights always tell the truth and knaves always lie. Five inhabitants speak:\n"
    "Ana: \"Bogdan and Emil are of different types.\"\nBogdan: \"At least one of Ana and Cristi is a knave.\"\n"
    "Cristi: \"Exactly two of us five are knights.\"\nDana: \"Ana and Cristi are the same type.\"\n"
    "Emil: \"Dana is a knave or Bogdan is a knight (or both).\"\nWho are the knights? Give the answer as a comma-separated list of names (or NONE)." + FMT))

# L2 - Monty Hall where the host does NOT know (read carefully)
items.append(dict(id='L2-capcana', kind='scurt', max_tokens=12000, want='1/2', grade='frac',
    prompt="A game show has 3 doors: one car, two goats. You pick door 1. The host, who does NOT know where the car is, "
    "opens one of the two other doors uniformly at random. It happens to be door 3 and it shows a goat. You are offered "
    "the chance to switch to door 2. What is the probability that switching wins the car? Give an exact fraction." + FMT))

# L3 - combinatorics (DP)
def cnt(n):
    tot = 0
    for s in itertools.product('ABC', repeat=n):
        w = ''.join(s)
        if 'AA' not in w and 'BC' not in w: tot += 1
    return tot
n3 = cnt(10)
items.append(dict(id='L3-combinatorica', kind='scurt', max_tokens=12000, want=str(n3), grade='int',
    prompt="How many strings of length 10 over the alphabet {A, B, C} contain neither the substring \"AA\" nor the substring \"BC\"?" + FMT))

# L4 - ordering with clues (6 people in 6 seats in a row), unique solution
P = ['Ion', 'Maria', 'Radu', 'Elena', 'Victor', 'Sorin']
def ok(o):
    pos = {p: i for i, p in enumerate(o)}
    return (abs(pos['Ion'] - pos['Maria']) == 1 and pos['Radu'] < pos['Elena']
            and abs(pos['Sorin'] - pos['Radu']) >= 3 and pos['Elena'] != 5 and pos['Maria'] == pos['Victor'] + 2
            and pos['Ion'] < pos['Sorin'] and pos['Elena'] - pos['Radu'] == 2)
sols = [o for o in itertools.permutations(P) if ok(o)]
assert len(sols) == 1, sols
items.append(dict(id='L4-ordonare', kind='scurt', max_tokens=12000, want=','.join(sols[0]), grade='seq',
    prompt="Six people (Ion, Maria, Radu, Elena, Victor, Sorin) sit in a row of seats numbered 1 to 6 from left to right.\n"
    "1. Ion and Maria sit next to each other.\n2. Radu sits to the left of Elena (not necessarily adjacent).\n"
    "3. Sorin and Radu are at least three seats apart (|seat difference| >= 3).\n"
    "4. Elena does not sit in seat 6.\n5. Maria sits exactly two seats to the right of Victor.\n6. Ion sits to the left of Sorin.\n"
    "7. There is exactly one person between Radu and Elena.\n"
    "Give the order from seat 1 to seat 6 as a comma-separated list of names." + FMT))

# A1/A2 - long-context attention: synthetic registry, multi-step questions
rnd = random.Random(7)
first = ['Andrei', 'Bianca', 'Cosmin', 'Daria', 'Eugen', 'Flavia', 'Gabriel', 'Horia', 'Ilinca', 'Iulian', 'Laura', 'Mihai',
         'Nicoleta', 'Ovidiu', 'Paula', 'Raluca', 'Sebastian', 'Teodora', 'Valentin', 'Zoe', 'Adrian', 'Corina', 'Dragos', 'Irina']
last = ['Popa', 'Ionescu', 'Dumitru', 'Stan', 'Stoica', 'Gheorghe', 'Rusu', 'Munteanu', 'Matei', 'Constantin', 'Serban',
        'Moldovan', 'Lazar', 'Barbu', 'Nistor', 'Florea', 'Toma', 'Ene', 'Dinu', 'Sandu']
cities = ['Cluj', 'Iasi', 'Brasov', 'Timisoara', 'Constanta', 'Oradea', 'Sibiu', 'Craiova']
teams = ['Atlas', 'Boreal', 'Cobalt', 'Delta', 'Ember', 'Fjord']
def registry(n, seed):
    r = random.Random(seed); people = []; used = set()
    while len(people) < n:
        nm = f"{r.choice(first)} {r.choice(last)}" if n <= 480 else f"{r.choice(first)} {chr(65 + r.randrange(26))}. {r.choice(last)}"
        if nm in used: continue
        used.add(nm)
        people.append(dict(id=f"E{1000 + len(people)}", name=nm, city=r.choice(cities), team=r.choice(teams),
                           year=r.randint(2005, 2024), badge=r.randint(100, 999)))
    for i, p in enumerate(people):
        p['mgr'] = people[r.randrange(0, max(1, i))]['id'] if i > 0 else None
    return people
def render(people, seed):
    r = random.Random(seed); lines = []
    notes = ["prefers remote work", "mentors interns", "on parental leave in 2019", "speaks German", "certified scrum master",
             "transferred from another branch", "volunteers at the library", "plays in the company football team"]
    for p in people:
        m = f"reports to {p['mgr']}" if p['mgr'] else "reports to the board"
        lines.append(f"Record {p['id']}: {p['name']}, team {p['team']}, based in {p['city']}, joined in {p['year']}, "
                     f"badge number {p['badge']}, {m}. Note: {r.choice(notes)}.")
    return '\n'.join(lines)
def a_item(iid, n, seed, maxt):
    people = registry(n, seed); by = {p['id']: p for p in people}
    # question 1: chain of 2 managers starting from a person uniquely identified by (city, team, year)
    keys = {}
    for p in people: keys.setdefault((p['city'], p['team'], p['year']), []).append(p)
    uniq = [v[0] for k, v in keys.items() if len(v) == 1 and v[0]['mgr'] and by[v[0]['mgr']]['mgr']]
    t = random.Random(seed + 1).choice(uniq[len(uniq) // 2:])
    gm = by[by[t['mgr']]['mgr']]
    # question 2: counting
    c, tm = t['city'], t['team']
    count = sum(1 for p in people if p['city'] == c and p['team'] == tm and p['year'] < 2015)
    prompt = (f"Below is a company registry with {n} records.\n\n" + render(people, seed) +
              f"\n\nQuestions:\n(a) Find the person who is in team {t['team']}, based in {t['city']} and joined in {t['year']}. "
              f"Who is the manager of that person's manager? Give that person's badge number.\n"
              f"(b) How many people in team {tm} based in {c} joined strictly before 2015?\n"
              "Answer with the badge number and the count, e.g. `ANSWER: 123; 4`.")
    return dict(id=iid, kind='lung' if n > 300 else 'scurt', max_tokens=maxt, want=f"{gm['badge']}; {count}", grade='pair', prompt=prompt)
items.append(a_item('A1-atentie-8k', 160, 11, 12000))
items.append(a_item('A2-atentie-24k', 480, 23, 16000))

# C1 — cod scurt
items.append(dict(id='C1-cod-durata', kind='scurt', max_tokens=12000, grade='code', test='t_c1.py', want='teste',
    prompt="Write a Python function `parse_duration(s: str) -> int` that returns a number of seconds.\n"
    "Rules:\n- Units: `d` (86400), `h` (3600), `m` (60), `s` (1). A duration is one or more `<number><unit>` parts, e.g. `1h30m`, `2d4h5s`.\n"
    "- Numbers are non-negative integers or decimals (`1.5h` = 5400). The total must be an integer number of seconds; otherwise raise ValueError.\n"
    "- Units must appear in strictly decreasing order (d, h, m, s) and at most once each: `30m1h` and `1h1h` are invalid.\n"
    "- An optional leading `-` negates the whole duration (`-1m30s` = -90). Surrounding whitespace is allowed; internal whitespace is not.\n"
    "- A bare number without unit, an empty string, an unknown unit, or `-` alone are invalid → ValueError.\n"
    "- Raise TypeError if `s` is not a str.\nReturn only the code in one ```python block (standard library only)."))
# C2 — cod lung
items.append(dict(id='C2-cod-expresii', kind='lung', max_tokens=20000, grade='code', test='t_c2.py', want='teste',
    prompt="Write a Python module (standard library only, do NOT use eval/exec/ast/compile) with a function `evaluate(expr: str, env: dict | None = None) -> int | float`.\n"
    "Grammar and semantics:\n- Numbers: integers (`42`) and decimals (`3.5`, `.5`). Identifiers `[A-Za-z_][A-Za-z0-9_]*` are variables looked up in `env`; unknown variable → NameError.\n"
    "- Binary operators with usual precedence: `+ -` (lowest), `* / %`, then `**` (highest, right-associative: `2**3**2` = 512).\n"
    "- Unary `-` and `+` bind tighter than `* /` but looser than `**`: `-2**2` = -4, `2*-3` = -6, `--3` = 3.\n"
    "- `/` is true division; if both operands are ints and the division is exact, return an int (`6/3` → 2 as int, `7/2` → 3.5). Division or modulo by zero → ZeroDivisionError.\n"
    "- Functions: `min(...)`, `max(...)` with one or more arguments, `abs(x)`; wrong arity → ValueError; unknown function → NameError.\n"
    "- Parentheses, arbitrary whitespace. Any syntax error (unbalanced parens, trailing operator, empty input, two numbers in a row, `1..2`) → ValueError (SyntaxError is not acceptable).\n"
    "Return only the code in one ```python block."))

# Hard tier (added after Qwen4 passed 8/8): two AIME 2025 problems + 48k attention with 3 hops.
# AIME_DIR must contain aime2025-I.jsonl / aime2025-II.jsonl ({"question", "answer"} per line, OpenCompass format);
# if it is missing, H1/H2 are skipped.
import os, re as _re
AD = Path(os.environ.get('AIME_DIR', 'aime'))
for part, k, iid in ((('II', 6, 'H1-aime-II-6'), ('I', 5, 'H2-aime-I-5')) if AD.is_dir() else ()):
    q = json.loads(open(AD / f'aime2025-{part}.jsonl').readlines()[k - 1])
    items.append(dict(id=iid, kind='greu', max_tokens=24000, grade='int', want=str(int(_re.match(r'\d+', q['answer']).group())),
        prompt=q['question'] + FMT.replace('<answer>', '<integer>')))
def a3(iid, n, seed, maxt):
    people = registry(n, seed); by = {p['id']: p for p in people}
    keys = {}
    for p in people: keys.setdefault((p['city'], p['team'], p['year']), []).append(p)
    uniq = [v[0] for k, v in keys.items() if len(v) == 1 and v[0]['mgr'] and by[v[0]['mgr']]['mgr'] and by[by[v[0]['mgr']]['mgr']]['mgr']]
    t = random.Random(seed + 1).choice(uniq[len(uniq) // 2:])
    ggm = by[by[by[t['mgr']]['mgr']]['mgr']]
    reports = sum(1 for p in people if p['mgr'] == ggm['id'])
    c = ggm['city']
    count = sum(1 for p in people if p['city'] == c and p['year'] > ggm['year'] and p['badge'] > 500)
    prompt = (f"Below is a company registry with {n} records.\n\n" + render(people, seed) +
              f"\n\nQuestions:\n(a) Find the person who is in team {t['team']}, based in {t['city']} and joined in {t['year']}. "
              "Follow the reporting chain upward three steps (manager of the manager of their manager). Give that person's badge number.\n"
              "(b) How many records report directly to the person found in (a)?\n"
              "(c) How many people are based in the same city as the person found in (a), joined strictly later than that person, and have a badge number greater than 500?\n"
              "Answer as `ANSWER: <badge>; <reports>; <count>`.")
    return dict(id=iid, kind='greu', max_tokens=maxt, want=f"{ggm['badge']}; {reports}; {count}", grade='triple', prompt=prompt)
items.append(a3('H3-atentie-48k', 960, 33, 24000))
json.dump(items, open(D / 'items.json', 'w'), ensure_ascii=False, indent=1)
for it in items: print(it['id'], it['want'], len(it['prompt']) // 4, 'tok~')
