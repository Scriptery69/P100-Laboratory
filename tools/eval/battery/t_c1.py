# [Claude] hidden tests for C1 - run as: python3 -I t_c1.py <path_to_solution.py>; prints "passed/total"
import importlib.util, sys
sp = importlib.util.spec_from_file_location('sol', sys.argv[1]); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
f = m.parse_duration
ok = [('1h30m', 5400), ('2d4h5s', 187205), ('1.5h', 5400), ('-1m30s', -90), ('  45s ', 45), ('0s', 0), ('1d', 86400),
      ('0.5m', 30), ('10m', 600), ('1h0.5m', 3630), ('3h2m1s', 10921), ('.5m', None)]
bad = ['30m1h', '1h1h', '', '-', '15', '1x', '1h 30m', '1.25m1.1s', 'h', '1hh', '--1s', '1.5.0h', '0.3s']
n = t = 0
for s, w in ok:
    t += 1
    try:
        if w is None:  # '.5m' - we accept 30 or ValueError
            try: r = f(s); n += (r == 30)
            except ValueError: n += 1
        else:
            n += (f(s) == w and isinstance(f(s), int))
    except Exception: pass
for s in bad:
    t += 1
    try: f(s)
    except ValueError: n += 1
    except Exception: pass
t += 1
try: f(5)
except TypeError: n += 1
except Exception: pass
print(f"{n}/{t}")
