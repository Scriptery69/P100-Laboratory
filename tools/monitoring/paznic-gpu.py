#!/usr/bin/python3
# [Claude] GPU watchdog for overclocked Tesla P100s ("paznic" = watchman).
#
# Every 10 s it reads, for every card: retired pages (SBE/DBE/pending), volatile ECC counters,
# new Xid lines in the kernel log, temperature and power.
#
# ALARM (new retired page, pending retirement, new uncorrectable ECC error, new Xid):
#   1. stop everything computing on the GPUs (user services matching STOP_UNITS + any CUDA process),
#      then drop the clocks to stock (nvidia-smi -ac 715,1328);
#   2. write a persistent alert file and call NOTIFY_CMD (optional, e.g. a desktop/chat notifier);
#   3. create the LOCKED file; while the alert is not acknowledged, any new CUDA process is killed
#      (your model launcher should refuse to start while LOCKED exists).
#      Acknowledge by adding the alert id to ACK_FILE (a JSON object {"<id>": true}).
#      After acknowledgement the reference is refreshed and the lock removed; clocks stay at stock
#      until you re-apply your overclock on purpose.
# WARNING only (notification + log, nothing stopped): new corrected ECC errors, temperature > 85 C.
#
# Config through environment variables:
#   PAZNIC_STATE   state dir (default ~/.local/state/gpu-watchdog)
#   NOTIFY_CMD     executable called with one message argument (optional)
#   STOP_UNITS     regex of systemd --user units to stop on alarm (default: llm-.*)
#   STOCK_CLOCKS   "mem,core" for nvidia-smi -ac (default 715,1328 = P100 stock)
# Needs passwordless `sudo -n nvidia-smi -ac` for the clock reset; the kernel log is read with journalctl
# (group adm), no root needed.
import json, os, re, signal, subprocess, time

ST = os.path.expanduser(os.environ.get('PAZNIC_STATE', '~/.local/state/gpu-watchdog')); os.makedirs(ST, exist_ok=True)
REF = os.path.join(ST, 'reference.json'); LOCKED = os.path.join(ST, 'LOCKED')
ALERTS = os.path.join(ST, 'alerts'); ACK_FILE = os.path.join(ST, 'acknowledged.json')
NOTIFY = os.environ.get('NOTIFY_CMD', '')
STOP_UNITS = re.compile(os.environ.get('STOP_UNITS', r'llm-.*'))
STOCK = os.environ.get('STOCK_CLOCKS', '715,1328')
F = 'index,retired_pages.sbe,retired_pages.dbe,retired_pages.pending,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,temperature.gpu,power.draw'

def log(m): print(time.strftime('%F %T'), m, flush=True)
def jload(p, d):
    try:
        with open(p) as f: return json.load(f)
    except (OSError, ValueError): return d
def jsave(p, d):
    t = p + '.tmp'
    with open(t, 'w') as f: json.dump(d, f, indent=1)
    os.replace(t, p)
def run(cmd, t=60):
    try: return subprocess.run(cmd, capture_output=True, text=True, timeout=t).stdout
    except (OSError, subprocess.SubprocessError) as e: log(f'error {cmd[:3]}: {e!r}'); return ''
def notify(m):
    if NOTIFY: run([NOTIFY, 'GPU WATCHDOG: ' + m], 30)

def read_gpus():
    out = {}
    for l in run(['nvidia-smi', '--query-gpu=' + F, '--format=csv,noheader,nounits'], 30).splitlines():
        p = [x.strip() for x in l.split(',')]
        if len(p) != 8: continue
        try:
            out[int(p[0])] = {'sbe': int(p[1]), 'dbe': int(p[2]), 'pending': p[3], 'corr': int(p[4]), 'uncorr': int(p[5]),
                              'temp': int(p[6]), 'w': float(p[7]) if p[7].replace('.', '', 1).isdigit() else -1.0}
        except ValueError: pass
    return out

def status(cur):
    return ' '.join(f"gpu{g}:{v['temp']}C/{v['w']:.0f}W" for g, v in sorted(cur.items()))

def xids():
    # (kernel monotonic timestamp, line) for lines containing Xid in the current boot
    out = []
    for l in run(['journalctl', '-k', '-b', '-o', 'short-monotonic', '--grep', 'Xid', '--no-pager', '-q'], 30).splitlines():
        m = re.match(r'\[\s*(\d+\.\d+)\]', l)
        if 'Xid' in l and m: out.append((float(m.group(1)), l))
    return out
def xid_max(xs): return max([t for t, _ in xs], default=0.0)

def stop_services():
    units = run(['systemctl', '--user', 'list-units', '--state=active,activating', '--plain', '--no-legend'], 30).split('\n')
    for u in (x.split()[0] for x in units if x.strip()):
        if STOP_UNITS.fullmatch(u):
            run(['systemctl', '--user', 'stop', u], 60); log(f'stopped {u}')

def kill_cuda():
    pids = set()
    for l in run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], 30).splitlines():
        p = l.split(',')[0].strip()
        if p.isdigit(): pids.add(int(p))
    for p in pids:
        try: os.kill(p, signal.SIGTERM); log(f'SIGTERM {p}')
        except OSError: run(['sudo', '-n', 'kill', '-TERM', str(p)], 10)
    if pids:
        time.sleep(5)
        for p in pids:
            if os.path.exists(f'/proc/{p}'):
                try: os.kill(p, signal.SIGKILL)
                except OSError: run(['sudo', '-n', 'kill', '-KILL', str(p)], 10)
                log(f'SIGKILL {p}')
    return pids

def stop_everything(reason):
    log('STOPPING all GPU work: ' + reason)
    stop_services()
    kill_cuda()
    log('clocks: ' + run(['sudo', '-n', 'nvidia-smi', '-ac', STOCK], 60).strip().replace('\n', ' '))

def raise_alarm(text):
    aid = 'gpu-watchdog-' + time.strftime('%Y%m%d-%H%M%S')
    os.makedirs(ALERTS, exist_ok=True)
    jsave(os.path.join(ALERTS, aid + '.json'), {'id': aid, 'title': 'GPU STOPPED: memory / driver error',
          'text': text + '\nAll GPU work was stopped and clocks set to stock. Nothing may start on the GPUs until acknowledged.',
          'state': 'active', 'since': time.strftime('%F %T')})
    with open(LOCKED, 'w') as f: f.write(aid + '\n' + text + '\n')
    notify('ALARM: ' + text + f' All GPU work stopped, clocks at stock ({STOCK}). Acknowledge alert {aid} to unlock.')
    return aid

def main():
    log('started')
    ref = jload(REF, None); cur = read_gpus()
    if not ref or set(map(str, cur)) != set(ref.get('gpu', {})):
        ref = {'gpu': {str(g): v for g, v in cur.items()}, 'xid': xid_max(xids()), 'alarm': None}
        jsave(REF, ref); log(f'new reference: {ref}')
    last_status = 0.0
    while True:
        try:
            cur = read_gpus(); xs = xids()
            if time.time() - last_status >= 60:              # temperature + power in the log once a minute
                log('status ' + status(cur)); last_status = time.time()
            with open('/proc/sys/kernel/random/boot_id') as f: boot = f.read().strip()
            if ref.get('boot') != boot:                      # after a reboot, Xid timestamps and volatile counters restart at 0
                ref['xid'] = 0.0 if ref.get('boot') else ref['xid']; ref['boot'] = boot
                for g, v in cur.items():
                    if str(g) in ref['gpu']: ref['gpu'][str(g)]['corr'] = v['corr']; ref['gpu'][str(g)]['uncorr'] = v['uncorr']
                jsave(REF, ref); log(f'boot {boot}: Xid/volatile reference reset')
            al = ref.get('alarm')
            if al:
                if al in jload(ACK_FILE, {}):
                    ref = {'gpu': {str(g): v for g, v in cur.items()}, 'xid': xid_max(xs), 'alarm': None, 'boot': ref.get('boot')}
                    jsave(REF, ref)
                    if os.path.exists(LOCKED): os.remove(LOCKED)
                    log('alarm acknowledged; reference refreshed, unlocked')
                    notify('alarm acknowledged. GPUs unlocked; clocks stay at stock until you re-apply the overclock.')
                else:
                    stop_services()          # services that start by themselves must not loop
                    k = kill_cuda()
                    if k: log(f'locked: killed CUDA processes {sorted(k)}')
                time.sleep(10); continue
            reasons, warnings = [], []
            for g, v in cur.items():
                r = ref['gpu'].get(str(g))
                if not r: continue
                if v['sbe'] > r['sbe'] or v['dbe'] > r['dbe']:
                    reasons.append(f"gpu {g}: retired pages {r['sbe']}+{r['dbe']} -> {v['sbe']}+{v['dbe']}")
                if v['pending'] != 'No' and r['pending'] == 'No': reasons.append(f'gpu {g}: page retirement pending')
                if v['uncorr'] > r['uncorr']: reasons.append(f"gpu {g}: UNCORRECTABLE errors {r['uncorr']} -> {v['uncorr']}")
                if v['corr'] > r['corr']:
                    warnings.append(f"gpu {g}: corrected errors {r['corr']} -> {v['corr']}"); r['corr'] = v['corr']
                if v['temp'] > 85 and r.get('temp_warn', 0) < time.time() - 600:
                    warnings.append(f"gpu {g}: {v['temp']}C"); r['temp_warn'] = time.time()
            test = os.path.join(ST, 'test-alarm')
            if os.path.exists(test):                         # touch this file to test the whole alarm path
                os.remove(test); reasons.append('watchdog TEST (not a real error)')
            new = [l for t, l in xs if t > ref['xid']]
            if new:
                reasons.append('new Xid: ' + ' | '.join(x[x.find('Xid'):][:160] for x in new[-3:]))
                ref['xid'] = xid_max(xs)
            if warnings:
                log('WARNING ' + '; '.join(warnings) + ' | ' + status(cur)); notify('warning (nothing stopped): ' + '; '.join(warnings)); jsave(REF, ref)
            if reasons:
                text = '; '.join(reasons); log('ALARM ' + text + ' | ' + status(cur))
                stop_everything(text)
                ref['alarm'] = raise_alarm(text); jsave(REF, ref)
        except Exception as e:
            log(f'loop error: {e!r}')
        time.sleep(10)

if __name__ == '__main__':
    main()
