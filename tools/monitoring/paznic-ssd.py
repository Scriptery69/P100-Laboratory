#!/usr/bin/python3
# [Claude] SSD watchdog: errors, bad sectors/blocks, wear, temperature.
# Every 10 minutes it reads SMART (smartctl -j) on all disks. It writes nothing to disk unless something changed
# (the reference is saved only on changes; the log gets one line per hour plus events), so it does not wear the SSDs itself.
# ALARM (persistent alert file + NOTIFY_CMD):
#   - overall SMART FAILED, NVMe critical_warning != 0;
#   - increase of: media_errors (NVMe), reallocated/pending/uncorrectable sectors, bad blocks,
#     program/erase errors, CRC errors (SATA);
#   - available spare drops;
#   - wear crosses a new 10% step (NVMe percentage_used / SATA normalized wear-leveling);
#   - temperature >= the drive's warning threshold (NVMe WCTEMP) or >= 65 C (SATA);
#     after one temperature alarm, a new one fires only after it cooled below threshold - 5 C.
# WARNING (NOTIFY_CMD only): new NVMe error-log entries (often benign), new minutes above the thermal threshold.
# Needs passwordless `sudo -n smartctl`. Config: PAZNIC_STATE, NOTIFY_CMD (see paznic-gpu.py).
import json, os, subprocess, time

ST = os.path.expanduser(os.environ.get('PAZNIC_STATE', '~/.local/state/gpu-watchdog')); os.makedirs(ST, exist_ok=True)
REF = os.path.join(ST, 'ssd-reference.json')
ALERTS = os.path.join(ST, 'alerts')
NOTIFY = os.environ.get('NOTIFY_CMD', '')
STEP = 600
SATA_BAD = {5: 'reallocated sectors', 196: 'reallocation events', 197: 'pending sectors',
            198: 'offline uncorrectable sectors', 187: 'reported uncorrectable errors', 183: 'runtime bad blocks',
            181: 'program fail count', 182: 'erase fail count', 179: 'used reserved blocks', 199: 'CRC errors (SATA cable)'}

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
    if NOTIFY: run([NOTIFY, 'SSD WATCHDOG: ' + m], 30)

def disks():
    try: d = json.loads(run(['lsblk', '-J', '-d', '-o', 'NAME,TYPE,MODEL,SERIAL']))
    except ValueError: return []
    return [x for x in d.get('blockdevices', []) if x.get('type') == 'disk' and not x['name'].startswith(('loop', 'zram', 'sr'))]

def read_disk(name):
    try: d = json.loads(run(['sudo', '-n', '/usr/sbin/smartctl', '-j', '-H', '-A', '-c', '/dev/' + name], 60))
    except ValueError: return None
    v = {'ok': d.get('smart_status', {}).get('passed', True), 'temp': d.get('temperature', {}).get('current')}
    n = d.get('nvme_smart_health_information_log')
    if n:
        th = d.get('nvme_composite_temperature_threshold', {})
        v.update(kind='nvme', cw=n.get('critical_warning', 0), media=n.get('media_errors', 0), errlog=n.get('num_err_log_entries', 0),
                 spare=n.get('available_spare'), spare_min=n.get('available_spare_threshold'), wear=n.get('percentage_used'),
                 wtime=n.get('warning_temp_time', 0), tmax=th.get('warning') or 70,
                 written_tb=round(n.get('data_units_written', 0) * 512e3 / 1e12, 1))
    else:
        t = {a['id']: a for a in d.get('ata_smart_attributes', {}).get('table', [])}
        v.update(kind='sata', bad={str(k): t[k]['raw']['value'] for k in SATA_BAD if k in t}, tmax=65,
                 wear=(100 - t[177]['value']) if 177 in t else ((100 - t[233]['value']) if 233 in t else None),
                 written_tb=round(t[241]['raw']['value'] * 512 / 1e12, 1) if 241 in t else None)
    return v

def raise_alarm(name, text):
    aid = 'ssd-' + time.strftime('%Y%m%d-%H%M%S') + '-' + name
    os.makedirs(ALERTS, exist_ok=True)
    jsave(os.path.join(ALERTS, aid + '.json'), {'id': aid, 'title': f'SSD {name}: problem',
          'text': text + '\nCheck the drive and back up what matters on it.', 'state': 'active', 'since': time.strftime('%F %T')})
    notify(f'ALARM {name}: {text}')
    log(f'ALARM {name}: {text}')

def check(r, v):
    a, w = [], []
    if not v['ok'] and r.get('ok', True): a.append('overall SMART: FAILED')
    if v['kind'] == 'nvme':
        if v['cw'] and v['cw'] != r.get('cw'): a.append(f"NVMe critical warning 0x{v['cw']:02x}")
        if v['media'] > r.get('media', 0): a.append(f"media/data errors {r.get('media', 0)} -> {v['media']}")
        if v['spare'] is not None and r.get('spare') is not None and v['spare'] < r['spare']:
            a.append(f"available spare {r['spare']}% -> {v['spare']}% (threshold {v['spare_min']}%)")
        if v['errlog'] > r.get('errlog', v['errlog']): w.append(f"NVMe error log {r['errlog']} -> {v['errlog']} (often benign)")
        if v['wtime'] > r.get('wtime', v['wtime']): w.append(f"{v['wtime'] - r['wtime']} min above the thermal threshold")
    else:
        for k, val in v['bad'].items():
            if val > r.get('bad', {}).get(k, val): a.append(f"{SATA_BAD[int(k)]} {r['bad'][k]} -> {val}")
    if v['wear'] is not None and r.get('wear') is not None and v['wear'] // 10 > r['wear'] // 10:
        a.append(f"wear passed {v['wear'] // 10 * 10}% (now {v['wear']}%)")
    t = v['temp']
    if t is not None:
        if t >= v['tmax'] and not r.get('hot'): a.append(f"temperature {t} C (threshold {v['tmax']} C)"); v['hot'] = True
        else: v['hot'] = r.get('hot', False) and t > v['tmax'] - 5
    return a, w

def main():
    log('started')
    ref = jload(REF, {}); last = 0
    while True:
        try:
            changed, state = False, []
            for d in disks():
                key = f"{d.get('model') or ''} {d.get('serial') or d['name']}".strip()
                v = read_disk(d['name'])
                if not v: continue
                r = ref.get(key)
                if r is None:
                    log(f'new disk in reference {d["name"]} {key}: {v}'); ref[key] = v; changed = True; continue
                a, w = check(r, v)
                if a: raise_alarm(d['name'], f"{key}: " + '; '.join(a))
                if w: notify(f"warning {d['name']} {key}: " + '; '.join(w)); log(f"WARNING {d['name']}: {w}")
                # the reference becomes the current value (one alarm per increase); it is written to disk only
                # if something other than temperature / TB written changed
                cmp = lambda x: {k: x.get(k) for k in x if k not in ('temp', 'written_tb')}
                if cmp(v) != cmp(r): changed = True
                ref[key] = v
                state.append(f"{d['name']}:{v['temp']}C wear{v['wear']}% {v['written_tb']}TB")
            if changed: jsave(REF, ref)
            if time.time() - last >= 3600: log('status ' + ' '.join(state)); last = time.time()
        except Exception as e:
            log(f'loop error: {e!r}')
        time.sleep(STEP)

if __name__ == '__main__':
    main()
