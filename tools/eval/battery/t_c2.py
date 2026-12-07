# [Claude] hidden tests for C2 - run as: python3 -I t_c2.py <path_to_solution.py>; prints "passed/total"
import importlib.util, sys
sp = importlib.util.spec_from_file_location('sol', sys.argv[1]); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
f = m.evaluate
def eq(a, b):
    return type(a) is type(b) and (a == b if isinstance(a, int) else abs(a - b) < 1e-9)
ok = [('1+2*3', 7), ('(1+2)*3', 9), ('2**3**2', 512), ('-2**2', -4), ('2*-3', -6), ('--3', 3), ('6/3', 2), ('7/2', 3.5),
      ('.5+1', 1.5), ('10%4', 2), ('2**-1', 0.5), ('min(3, 1, 2)', 1), ('max(1)', 1), ('abs(-7)', 7), ('max(2, 3) * 2', 6),
      ('  ( 4 )  ', 4), ('x*2+y', 7, {'x': 3, 'y': 1}), ('-x**2', -9, {'x': 3}), ('8/2/2', 2), ('2-3-4', -5),
      ('abs(min(-1, -5))+1', 6), ('3.0*2', 6.0), ('1-+2', -1), ('(2)**(3)', 8)]
errs = [('1/0', ZeroDivisionError), ('5%0', ZeroDivisionError), ('z+1', NameError, {}), ('foo(1)', NameError),
        ('abs(1,2)', ValueError), ('min()', ValueError), ('(1+2', ValueError), ('1+2)', ValueError), ('1+', ValueError),
        ('', ValueError), ('1 2', ValueError), ('1..2', ValueError), ('*3', ValueError), ('max(1,)', ValueError)]
n = t = 0
for c in ok:
    t += 1
    try: n += eq(f(c[0], c[2] if len(c) > 2 else None), c[1])
    except Exception: pass
for c in errs:
    t += 1
    try: f(c[0], c[2] if len(c) > 2 else None)
    except c[1]: n += 1
    except Exception: pass
print(f"{n}/{t}")
