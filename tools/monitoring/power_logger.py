#!/usr/bin/env python3
# [Claude] Power/thermal logger: one line per second, fsync after every line,
# so the data survives on disk up to the last second if the machine freezes or loses power.
# GPUs: power, temperature, clocks, utilization, P-state, throttle reasons, memory used.
# CPUs: max temperature per socket (coretemp). Plus load average and available RAM.
# Logs go to ./logs/power-YYYY-MM-DD.log next to this script and are kept KEEP_DAYS days.
import glob, os, subprocess, sys, time

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
KEEP_DAYS = 14
Q = ('index,power.draw,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,'
     'pstate,clocks_throttle_reasons.active,memory.used')

def cpu_temps():
    out = []
    for h in sorted(glob.glob('/sys/class/hwmon/hwmon*')):
        try:
            if open(h + '/name').read().strip() != 'coretemp':
                continue
            t = [int(open(f).read()) for f in glob.glob(h + '/temp*_input')]
            out.append(str(max(t) // 1000) if t else '?')
        except OSError:
            pass
    return '/'.join(out) or '?'

def misc():
    try:
        load = open('/proc/loadavg').read().split()[0]
        m = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
        avail = m['MemAvailable'] // 1048576
    except Exception:
        load, avail = '?', '?'
    return load, avail

def cleanup():
    lim = time.time() - KEEP_DAYS * 86400
    for f in glob.glob(os.path.join(DIR, 'power-*.log')):
        if os.path.getmtime(f) < lim:
            os.remove(f)

def main():
    os.makedirs(DIR, exist_ok=True)
    cleanup()
    p = subprocess.Popen(['nvidia-smi', '--query-gpu=' + Q, '--format=csv,noheader,nounits',
                          '-lms', '1000'], stdout=subprocess.PIPE, text=True, bufsize=1)
    rows, day, fh = [], None, None
    for line in p.stdout:
        f = [x.strip() for x in line.split(',')]
        if not f or not f[0].isdigit():
            continue
        if f[0] == '0' and rows:
            rows = []
        # idx:W/°C/SM/MEM/util%/Pstate/throttle/memMiB
        rows.append(f'g{f[0]}={f[1]}W/{f[2]}C/{f[3]}/{f[4]}/{f[5]}%/{f[6]}/{f[7]}/{f[8]}M')
        if len(rows) < 4:
            continue
        tot = 0.0
        for r in rows:
            try: tot += float(r.split('=')[1].split('W')[0])
            except ValueError: pass
        load, avail = misc()
        now = time.localtime()
        d = time.strftime('%Y-%m-%d', now)
        if d != day:
            if fh: fh.close()
            day = d
            fh = open(os.path.join(DIR, f'power-{d}.log'), 'a')
            cleanup()
        fh.write(f"{time.strftime('%H:%M:%S', now)} tot={tot:.0f}W cpu={cpu_temps()}C "
                 f"load={load} ramfree={avail}G " + ' '.join(rows) + '\n')
        fh.flush(); os.fsync(fh.fileno())
        rows = []
    return p.wait()

if __name__ == '__main__':
    sys.exit(main())
