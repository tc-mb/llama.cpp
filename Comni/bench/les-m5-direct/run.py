"""M5 Metal. One model at a time. Invoke from the synchronized repository root."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import plistlib
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import layer_plan

REPO = Path(__file__).resolve().parents[3]
WINDOWS = (32, 48, 64, 80)
ARMS = ('c32', 'c48', 'c64', 'c80', 'mc4711', 'mc4800')
GROUPS = {'core': ('t1', 't5', 't7', 'long_4k'), 'extra': ('t2', 't3', 't4', 't6', 't8')}
GROUPS['metal'] = ('t1', 't5', 't7', 't8', 'long_4k')
GROUPS['metal-extra'] = ('t2', 't3', 't4', 't6')
GROUPS['layer'] = ('t7', 't8', 'long_4k')
GROUPS['layer-extra'] = ('t2', 't3', 't4', 't6')
GROUPS['layer-fit'] = ('t1', 't5')
GROUPS['timing'] = ('t2', 't7', 't8')
GROUPS['trial'] = ('t8', 't7', 't2')
GROUPS['trial-extra'] = ('t1', 't3', 't4', 't5', 't6', 'long_4k')
GROUPS['direct'] = GROUPS['trial'] + GROUPS['trial-extra']
GROUPS['stable'] = GROUPS['direct']
METAL_ARMS = ('c48', 'e48', 'c80', 'e80')
LAYER_ARMS = ('c48', 'w48', 'c80', 'w80')
for suffix in ('','-extra','-fit'):
    GROUPS['combo'+suffix] = GROUPS['layer'+suffix]
    GROUPS['aligned'+suffix] = GROUPS['layer'+suffix]
    GROUPS['capped'+suffix] = GROUPS['layer'+suffix]
PAIRED = {'metal':METAL_ARMS, 'layer':LAYER_ARMS, 'combo':('c80','x80','e80','w80'),
          'trial':('c48','s48','a48','f48'),
          'direct':('a48','mc4711'), 'stable':('b48','mc4711'),
          'aligned':('e48','mc4711','x80','mc4800'), 'capped':('e48','r48','x80','z80'),
          'read4':('c48','f48','c80','f80'), 'depth10':('c48','k48','c80','k80')}
for experiment in ('read4','depth10'):
    GROUPS[experiment] = GROUPS['metal']
    GROUPS[experiment+'-extra'] = GROUPS['metal-extra']
LIMIT = 8192
ORIGINAL = 'MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf'
PACKED = 'LCO-MiniCPM-V-4_7-35B-A3B-Q4_K_M_les.gguf'
CLEAN = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_', 'GGML_', 'DYLD_', 'LES_'))}


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(*args):
    return subprocess.check_output(args, env=CLEAN, text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')


def device_reads():
    # Query each driver once. Descendant nodes can repeat their parent's counters.
    data = subprocess.check_output(['/usr/sbin/ioreg', '-a', '-r', '-c', 'IOBlockStorageDriver', '-d', '2'], env=CLEAN)
    devices = [r['Statistics'] for r in plistlib.loads(data)
               if any('APPLE SSD' in c.get('IORegistryEntryName', '') for c in r.get('IORegistryEntryChildren', []))]
    check(len(devices)==1, 'expected one internal SSD')
    dev = devices[0]
    return dict(time=now(), bytes=dev['Bytes (Read)'], operations=dev['Operations (Read)'])


def memory():
    raw = read('/usr/sbin/sysctl', '-n', 'vm.swapusage', 'kern.memorystatus_vm_pressure_level').splitlines()
    vm = read('/usr/bin/vm_stat')
    keys = ('Swapouts', 'Pageouts', 'Pages free', 'Pages wired down', 'Pages occupied by compressor', 'File-backed pages')
    return dict(time=now(), pressure=int(raw[1]), swap=float(re.search(r'used\s*=\s*([0-9.]+)M', raw[0])[1]),
                **{k: int(re.search(k+r':\s*(\d+)', vm)[1]) for k in keys})


def idle():
    return subprocess.run(['/usr/bin/pgrep', '-x', 'llama-completion|llama-server|llama-cli|llama-bench|llama-mtmd-cli|phases']).returncode == 1


def stable():
    prior = None
    count = 0
    for _ in range(61):
        m = memory()
        if m['pressure'] == 1 and idle():
            count = count+1 if prior and prior['Swapouts']==m['Swapouts'] and m['swap']<=prior['swap'] else 1
            prior = m
            if count == 4:
                return m
        else:
            prior = None
            count = 0
        time.sleep(10)
    raise RuntimeError('memory or competing process did not settle')


class MemoryStop(RuntimeError):
    pass


def guard(m, initial):
    if (m['pressure'] != 1 or m['Swapouts'] != initial['Swapouts'] or
            m['swap'] > initial['swap'] or m['Pageouts'] - initial['Pageouts'] >= 4096):
        raise MemoryStop(f'memory stop {initial} -> {m}')


def measure(folder, name, command, initial, meta, limit=LIMIT):
    def f(ext):
        return folder/(name+'.'+ext)
    check(idle(), 'another model is running')
    before = memory()
    if before['pressure'] != 1 or before['Swapouts'] != initial['Swapouts'] or before['swap'] > initial['swap']:
        raise MemoryStop(f'before {name}: {initial} -> {before}')
    samples = [before]
    cmd = ['/usr/bin/time', '-l', '-o', str(f('time')), '/usr/bin/env'] + command
    with (folder/'commands.jsonl').open('a') as out:
        print(json.dumps(dict(name=name, cmd=cmd, before=before, **meta)), file=out)
    print(now(), name, 'start', flush=True)
    t0 = time.monotonic()
    with f('out').open('xb') as out, f('log').open('xb') as log:
        io_start = device_reads()
        p = subprocess.Popen(cmd, env=CLEAN, stdout=out, stderr=log, start_new_session=True)
        try:
            while True:
                try:
                    p.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
                m = memory()
                samples.append(m)
                guard(m, before)
                check(time.monotonic()-t0 < 240, 'timeout '+name)
                if p.returncode is not None:
                    break
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
            f('mem').write_text(json.dumps(samples, indent=2)+'\n')
    io_end = device_reads()
    check(io_end['bytes']>=io_start['bytes'], 'SSD counters reset')
    check(p.returncode==0, f'{name} rc={p.returncode}')
    perf = f('time').read_text()
    peak = int(re.search(r'(\d+)\s+peak memory footprint', perf)[1])/2**20
    check(peak <= limit, f'{name} peak footprint {peak:.1f} MiB (limit {limit})')
    wall = float(re.search(r'([\d.]+)\s+real', perf)[1])
    return dict(wall=wall, peak=peak, pressure_samples=len(samples), io_start=io_start, io_end=io_end,
                ssd_mib=(io_end['bytes']-io_start['bytes'])/2**20,
                pageouts=samples[-1]['Pageouts']-before['Pageouts'], sha=sha(f('out')))


def parse(log, arm, dialogue, aligned=False, tier_window=None):
    for marker in ('MTL0 (Apple M5)', 'offloaded 41/41'):
        check(marker in log, 'missing '+marker)
    check(not re.search(r'fallback to shared bank|F_NOCACHE .*failed|failed to set F_NOCACHE|out of memory', log, re.I), 'runtime fallback')
    result = {}
    commits = [int(n) for n in re.findall(r'ggml_metal_free: early commits = (\d+)', log)]
    if aligned and arm.startswith('mc'):
        # The official cache can produce graphs outside the eligible size range.
        # Require proof that the same switch was enabled and report the actual count.
        check(commits, 'missing Metal submission counter on official control')
        result['early_commits'] = sum(commits)
    elif arm.startswith(('e','x','r','z')):
        check(sum(commits)>0, 'no early Metal command buffers')
        result['early_commits'] = sum(commits)
    else:
        check(not commits, 'unexpected early Metal submissions')
    if not dialogue:
        check('OPENMP = 1' in log and 'n_threads = 4' in log, 'cpu setup')
        times = re.findall(r'common_perf_print:\s+(?:prompt )?eval time\s*=\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs)', log)
        check(len(times)==2 and int(times[1][1])==127, 'invalid eval counts')
        pp, tg = [1000*int(n)/float(ms) for ms,n in times]
        result.update(pp=pp, tg=tg, tokens=int(times[0][1]), steps=127)
    if arm.startswith('mc'):
        check(not re.search(r'direct I/O read failed|disabled after a failed read|no direct I/O for|no pinned buffer for|direct I/O is not used', log, re.I), 'direct I/O fallback')
        for marker in ('direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)', 'reading the uploaded experts with direct I/O',
                       '0% of the misses on the CPU'):
            check(marker in log, 'missing '+marker)
        check('lookahead-prefetch:' not in log and 'pack_layers=' not in log, 'unexpected LES')
        cache = re.search(r'MTL0 MoE cache size =\s*([\d.]+) MiB', log)
        warm = re.search(r'populated (\d+)/(\d+) MoE cache slots', log)
        direct = re.search(r'llama_moe_cache: direct I/O: ([\d.]+) MiB read', log)
        info = re.search(r'ubatch <= 8: hits = (\d+), misses = (\d+) \(0 on the CPU\), hit rate = ([\d.]+)%', log)
        check(cache and 0 <= int(arm[2:])-float(cache[1]) < 16, 'incorrect cache size')
        check(warm and warm[1]==warm[2] and int(warm[1])>0 and direct and float(direct[1])>0 and info, 'cache inactive')
        result.update(mib=float(cache[1]), mc_slots=int(warm[1]), mc_hits=int(info[1]), mc_misses=int(info[2]),
                      mc_hit_pct=float(info[3]), mc_read_mib=float(direct[1]))
    else:
        c = int(arm[1:])
        depth = 10 if arm.startswith('k') else 8
        read_cap = 4 if arm.startswith(('f','r','z')) else depth
        check(c in WINDOWS if tier_window is None else c == tier_window, 'window')
        resident = min(c, 32) if tier_window is not None else 32
        for marker in ('bypass (F_NOCACHE=1)', 'pack_layers=40/40 bank=256', 'preadv=on',
                       '40 layers bound decode tensors', f'on cache={c} + prefetch={depth} slots/layer (unified LRU)',
                       f'prefill-resident: on up to {resident} ', f'lookahead-prefetch: on depth={depth} read={read_cap} window=on'):
            check(marker in log, 'missing '+marker)
        slot = re.search(r'MoE slot bank .*? ([\d.]+) MiB resident; .*?decode windows \(c=(\d+),', log)
        look = re.search(r'lookahead-prefetch: armed=[^\n]+', log)
        bank = re.search(r'decode-bank-l0: hits=(\d+) loads=(\d+)', log)
        total = re.search(r'total\[final\]: miss=(\d+) bytes=([\d.]+) MiB pread=(\d+)ms', log)
        check(slot and int(slot[2])==c and look and bank and int(bank[1])>0 and total, 'LES counters')
        counters = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', look[0])}
        check(counters['published']>0 and counters['pf_used']>0, 'no consumed prefetch')
        result.update(mib=float(slot[1]), bank_hits=int(bank[1]), bank_loads=int(bank[2]), les_read_mib=float(total[2]),
                      main_miss=counters['miss_pred']+counters['miss_unpred'], **counters)
        if dialogue:
            check('prefill #4' in log and 'decode #480' in log, 'missing phase transition')
    return result


def file_ids(args):
    result = {}
    for model in (ORIGINAL, PACKED):
        st = (args.models/model).lstat()
        result[model] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]
    return result


def cache_action(args, mode):
    check(idle(), 'another model is running during cache check')
    check(file_ids(args) == args.files, 'model identity or modification time changed')
    output = read(str(args.helper), mode, str(args.models/ORIGINAL), str(args.models/PACKED))
    if mode != 'inspect':
        return
    lines = output.splitlines()
    check(len(lines) == 2, 'missing page counters')
    result = {}
    for model, line in zip((ORIGINAL, PACKED), lines):
        r = json.loads(line)
        check(r['page_size'] == 16384 and r['pages'] == (args.files[model][2]+16383)//16384 and
              0 <= r['resident'] <= r['pages'], 'invalid page counters')
        result[model] = r
    return result


def clear_models(args):
    for attempt in range(3):
        cache_action(args, 'evict')
        pages = cache_action(args, 'inspect')
        if empty(pages):
            return pages
        print(now(), 'residual pages', attempt+1, pages, flush=True)
        time.sleep(0.5)
    return pages


def empty(pages):
    return all(v['resident'] == 0 and v['sample_mask'] == 0 for v in pages.values())


def calibrate(args, folder, initial):
    path = folder/'calibration.json'
    record = {'before':cache_action(args, 'inspect'), 'clean':clear_models(args)}
    path.write_text(json.dumps(record, indent=2)+'\n')
    check(empty(record['clean']), 'calibration: resident pages after invalidation')
    cache_action(args, 'touch')
    record['touched'] = cache_action(args, 'inspect')
    record['after'] = clear_models(args)
    path.write_text(json.dumps(record, indent=2)+'\n')
    guard(memory(), initial)
    check(all(v['sample_mask'] == 255 and v['resident'] >= 8 for v in record['touched'].values()),
          'failed to detect the eight control pages per model')
    check(empty(record['after']), 'calibration: control pages still present')
    print(now(), 'cache calibration ok', [v['resident'] for v in record['touched'].values()], flush=True)


def prepare_cache(args, folder, name, cold, initial):
    t0 = time.monotonic()
    record = dict(cold=cold, start=now(), before=cache_action(args, 'inspect'))
    if cold:
        record['ready'] = clear_models(args)
    else:
        record['ready'] = record['before']
    record.update(end=now(), elapsed=time.monotonic()-t0)
    (folder/(name+'.cache.json')).write_text(json.dumps(record, indent=2)+'\n')
    check(not cold or empty(record['ready']), 'nonzero residency before '+name)
    guard(memory(), initial)
    return record


def launch(args, folder, name, case, arm, initial, manifest):
    dialogue = case == 'phases'
    mc = arm.startswith('mc')
    bin_dir = args.build/'build/bin'
    exe = args.build/'phases' if dialogue else bin_dir/'llama-completion'
    model = args.models/(ORIGINAL if mc else PACKED)
    lib = bin_dir/'libllama.dylib'
    settings = ['LLAMA_MOE_CACHE_DIRECT_IO=1'] if mc else ['LLAMA_MOE_F_NOCACHE=1', 'LLAMA_MOE_IO_PRIORITY=1']
    aligned = args.group.startswith('aligned')
    if args.group == 'timing':
        settings.append('LLAMA_MOE_PROFILE_DECODE=1')
    if arm == 's48':
        settings.append('LLAMA_MOE_SPLIT_SINGLE=1')
    if arm in ('a48', 'b48'):
        settings.append('LLAMA_MOE_ADAPT_READ=1')
    if arm == 'b48':
        settings.append('LLAMA_MOE_RETAIN_REUSE=1')
    if aligned or arm.startswith(('e','x','r','z')):
        settings.append('GGML_METAL_EARLY_COMMIT=1')
    if arm.startswith(('w','x','z')):
        settings.append(layer_plan.override(args.widths[arm[1:]]))
    if arm.startswith(('f','r','z')):
        settings.append('LLAMA_MOE_PREFETCH_READ=4')
    if arm.startswith('k'):
        # Keep the physical size of each unified window fixed at 56 or 88.
        settings.extend(['LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=10',
                         layer_plan.override([int(arm[1:])-2]*40)])
    if args.group == 'routes':
        settings.append(f'LLAMA_MOE_CACHE_TRACE={args.trace}')
    command = [f'DYLD_LIBRARY_PATH={bin_dir}:{Path.home()}/.local/libomp/lib', 'DYLD_PRINT_LIBRARIES=1'] + settings + [str(exe)]
    if dialogue:
        prompts = [args.inputs/f'turn{i}.txt' for i in range(1, 5)]
        command.extend([str(model), arm[1:]] + [str(p) for p in prompts])
    else:
        prompts = [args.inputs/(case+'.txt')]
        command.extend(['-m', str(model), '-f', str(prompts[0]), '-no-cnv', '-n', '128', '--ignore-eos',
                        '--temp', '0', '-s', '42', '--fit', 'off', '-c', '8192' if case=='long_4k' else '4096',
                        '-b', '512', '-ub', '512', '-t', '4', '-tb', '4', '-ngl', '99', '--perf', '-lv', '4', '-nr'])
        if mc:
            command.extend(['-cmoe', '--moe-cache-mib', arm[2:], '--moe-cache-cpu-share', '0'])
        else:
            command.extend(['--moe-slot-bank', '256', '--moe-decode-window', arm[1:], '--moe-prefill-resident', '32'])
    for p in prompts:
        check(sha(p)==manifest['input'][p.name], 'changed prompt '+p.name)
    meta = dict(arm=arm, case=case, exe=sha(exe), lib=sha(lib), metal=sha(bin_dir/'libggml-metal.dylib'),
                cpu=sha(bin_dir/'libggml-cpu.dylib'), expected=manifest['expected'][case], inputs=[sha(p) for p in prompts])
    if args.helper:
        cold = args.cold or name.startswith('cold')
        meta['cache'] = prepare_cache(args, folder, name, cold, initial)
    result = measure(folder, name, command, initial, meta)
    if args.helper:
        result.update(cache=meta['cache'], post_cache=cache_action(args, 'inspect'))
        guard(memory(), initial)
    check(result['sha']==meta['expected'], 'output differs from reference '+name)
    if dialogue:
        check(len((folder/(name+'.out')).read_text().splitlines())==512, 'dialogue length')
    log = (folder/(name+'.log')).read_text(errors='replace')
    for key in (str(exe), str(bin_dir/'libllama.'), str(bin_dir/'libggml-metal.'), str(bin_dir/'libggml-cpu.'), 'libomp.dylib'):
        check(key in log, 'wrong library or executable '+key)
    check(meta['lib']==sha(lib), 'build changed')
    result.update(parse(log, arm, dialogue, aligned))
    split = re.findall(r'decode-split: reads=(\d+)', log)
    adapt = re.findall(r'decode-adapt: busy=(\d+) idle=(\d+)', log)
    check(bool(split)==(arm=='s48') and bool(adapt)==(arm in ('a48','b48')), 'wrong decode switches')
    boosts = set(re.findall(r'decode-reuse: boosted=([0-9]+)', log))
    check(bool(boosts)==(arm=='b48'), 'wrong retention switch')
    if boosts:
        check(len(boosts)==1 and int(next(iter(boosts)))>0, 'inactive retention')
        result['boosts'] = int(next(iter(boosts)))
    if split:
        check(len(set(split))==1 and int(split[0])>0, 'split inactive')
        result['split'] = int(split[0])
    if adapt:
        check(len(set(adapt))==1 and int(adapt[0][0])>0, 'adaptive limit inactive')
        result['busy'], result['idle'] = map(int, adapt[0])
    if args.group == 'timing':
        layers = {}
        for line in re.findall(r'decode-profile: [^\n]+', log):
            data = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', line)}
            check(data == layers.setdefault(data['layer'], data), 'conflicting layer counters')
        check(set(layers)==set(range(40)), 'incomplete profile')
        check(all(d['steps']==127 and d['elapsed_ns'] >= d['install_ns']+d['wait_ns']
                  and d['install_ns'] >= d['single_ns'] for d in layers.values()), 'inconsistent layer timing')
        for a,b in [('misses','main_miss'), ('published','published')]:
            check(sum(d[a] for d in layers.values())==result[b], 'inconsistent '+a)
        check(sum(d['immediate']+d['later'] for d in layers.values())==result['pf_used'], 'first uses')
        result['layers'] = list(layers.values())
    else:
        check('decode-profile:' not in log, 'unexpected profiling')
    if (aligned or args.group in ('direct','stable')) and mc:
        check(result['mib'] == {'mc4711':4708.12, 'mc4800':4798.95}[arm], 'official budget changed')
    if not mc and args.group.split('-')[0] in ('layer','read4','depth10','combo','aligned','capped','timing','trial','direct','stable'):
        c = arm[1:]
        check(result['mib'] == {'48':4710.75, '80':7035.75}[c], 'expert budget changed')
        tag = 'on' if arm.startswith(('w','k','x','z')) else 'off'
        depth = 10 if arm.startswith('k') else 8
        widths = args.widths[c] if arm.startswith(('w','x','z')) else [int(c)+8-depth]*40
        check(sum(widths)+depth*40 == (int(c)+8)*40, 'physical slot count')
        prefix = ' '.join(f'{i}:{w+depth}' for i,w in enumerate(widths[:6]))
        check(f'layer widths {tag})' in log and f'(first MoE layers {prefix} ' in log, 'window override')
        result['widths'] = widths
    result['read_ratio'] = result['ssd_mib']/result['mc_read_mib' if mc else 'les_read_mib']
    result.update(name=name, arm=arm, case=case, phase=name.split('.')[0])
    (folder/(name+'.json')).write_text(json.dumps(result, indent=2)+'\n')
    speed = '' if dialogue else " pp=%.2f tg=%.2f" % (result['pp'], result['tg'])
    print(f"{now()} {name} ok{speed} footprint={result['peak']:.1f} wall={result['wall']:.2f} "
          f"ssd_mib={result['ssd_mib']:.1f} ratio={result['read_ratio']:.4f}", flush=True)
    # Device-wide counters provide context, including unrelated and non-expert reads.
    return result


def schedule(index, paired=None):
    # Rotate three pairs and alternate order inside each pair, keeping comparisons adjacent.
    pairs = [('c48', 'mc4711'), ('c80', 'mc4800'), ('c32', 'c64')]
    if paired:
        pairs = [paired[i:i+2] for i in range(0, len(paired), 2)]
    for r in range(5):
        start = ((r+index)//2 if paired else r+index)%len(pairs)
        groups = pairs[start:]+pairs[:start]
        reverse = (r+index if paired else r)%2
        yield [a for pair in groups for a in (pair[::-1] if reverse else pair)]


def run(args, folder, initial):
    manifest = json.loads((args.inputs/'manifest.json').read_text())
    meta = {'head':read('git','rev-parse','HEAD'), 'build':(args.build/'revision').read_text().strip(),
            'os':read('sw_vers','-productVersion'), 'memory':initial, 'group':args.group, 'limit':LIMIT,
            'manifest':sha(args.inputs/'manifest.json'), 'binaries':(args.build/'binaries.sha256').read_text(),
            'original':(args.build/'original.sha256').read_text().split()[0],
            'packed':(args.build/'packed.sha256').read_text().split()[0]}
    if args.group == 'stable':
        meta['harness'] = read('git','-C',str(REPO),'rev-parse','HEAD')
    if args.helper:
        meta.update(files=args.files, cache_probe=sha(args.helper), mode='cold' if args.cold else 'pilot')
    if args.profile:
        path = args.profile/'profile.json'
        source = json.loads((args.profile/'metadata.json').read_text())
        check((args.profile/'complete').exists() and (args.profile.parent/'exit-code').read_text().strip()=='0',
              'incomplete route profile')
        if args.group.startswith(('combo','aligned','capped')):
            check(sha(path) == args.profile_sha and source['head'] == args.profile_head, 'wrong frozen profile')
            subprocess.run(['git','diff','--exit-code',source['head'],'HEAD','--',
                            'Comni/bench/les-m5-direct/layer_plan.py'],check=True)
        else:
            check(source['head']==meta['head'], 'different calibration revision')
        check(source['group']=='routes' and all(source[k]==meta[k] for k in
              ('build','manifest','binaries','original','packed','files','mode')), 'incompatible route profile')
        profile = json.loads(path.read_text())
        args.widths = layer_plan.plan(profile['cases'])
        check(args.widths == profile['widths'], 'profile does not reproduce')
        meta.update(profile=sha(path), widths=args.widths)
    (folder/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    if args.group == 'pilot':
        for label in ('natural', 'cold'):
            if label == 'cold':
                calibrate(args, folder, initial)
            for i, arm in enumerate(('c48', 'mc4711', 'mc4711', 'c48')):
                launch(args, folder, f'{label}{i}.t1.{arm}', 't1', arm, initial, manifest)
        return
    if args.cold:
        calibrate(args, folder, initial)
    if args.group == 'timing':
        for i, case in enumerate(GROUPS['timing']):
            for arm in (('c48','f48') if i%2==0 else ('f48','c48')):
                launch(args, folder, f'probe.{case}.{arm}', case, arm, initial, manifest)
        return
    if args.group == 'routes':
        cases = {}
        for case in GROUPS['layer-fit']:
            args.trace = args.helper.parent/f'{folder.name}.{case}.mct'
            check(not args.trace.exists(), 'trace already exists')
            r = launch(args, folder, f'fit.{case}.mc4711', case, 'mc4711', initial, manifest)
            cases[case] = layer_plan.summarize(args.trace, r['tokens'], r['mc_hits']+r['mc_misses'])
        profile = dict(cases=cases, widths=layer_plan.plan(cases))
        (folder/'profile.json').write_text(json.dumps(profile)+'\n')
        print(now(), 'proposed windows', profile['widths'], flush=True)
        return
    if args.group=='storage':
        for i,arm in enumerate(('c48','mc4711','c48','e48','c80','e80','mc4800','c48')):
            launch(args,folder,f'probe{i}.t1.{arm}','t1',arm,initial,manifest)
        return
    paired = PAIRED.get(args.group.split('-')[0])
    if args.group.endswith('dialogue'):
        for arm in paired or ARMS[:4]:
            launch(args, folder, f'phases.{arm}', 'phases', arm, initial, manifest)
        return
    for index, case in enumerate(GROUPS[args.group]):
        expected_tokens = None
        for i, arms in enumerate([paired or ARMS]+list(schedule(index, paired))):
            phase = f'r{i}' if i else 'warm'
            for arm in arms:
                r = launch(args, folder, f'{phase}.{case}.{arm}', case, arm, initial, manifest)
                if expected_tokens is None:
                    expected_tokens = r['tokens']
                check(r['tokens']==expected_tokens, 'input token count differs')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('group', choices=[*GROUPS, 'dialogue', 'metal-dialogue', 'storage', 'pilot',
                                          'routes', 'layer-dialogue', 'read4-dialogue', 'depth10-dialogue',
                                          'combo-dialogue', 'capped-dialogue', 'trial-dialogue'])
    parser.add_argument('--profile-sha', help='frozen calibration SHA-256 for the combined run')
    parser.add_argument('--profile-head', help='frozen calibration commit for the combined run')
    parser.add_argument('--profile', type=lambda s: Path(s).resolve(), help='completed routes attempt directory')
    parser.add_argument('--cold', action='store_true', help='invalidate and check both model mappings before each process')
    for arg in ('build', 'models', 'inputs', 'output'):
        parser.add_argument(arg, type=lambda s: Path(s).resolve())
    args = parser.parse_args()
    check(args.group.startswith(('layer','combo','aligned','capped')) == bool(args.profile), 'only window allocation groups require --profile')
    if args.group.startswith(('combo','aligned','capped')):
        check(re.fullmatch('[a-f0-9]{64}', args.profile_sha or '') and re.fullmatch('[a-f0-9]{40}', args.profile_head or ''),
              'combined run requires a frozen profile and commit')
    else:
        check(not args.profile_head and not args.profile_sha, 'only combined runs use a frozen profile')
    if args.profile or args.group.split('-')[0] in ('routes','read4','depth10','timing','trial','direct','stable'):
        check(args.cold, 'window and prefetch experiments require --cold')
    check(not args.cold or args.group not in ('pilot', 'storage'), 'diagnostic groups choose their own cache policy')
    if args.group == 'stable':
        check(not read('git','-C',str(REPO),'status','--porcelain'), 'dirty benchmark checkout')
        check(Path.cwd()==Path(read('git','rev-parse','--show-toplevel')), 'start at the runtime repository root')
        check(read('git','rev-parse','HEAD')==(args.build/'revision').read_text().strip(), 'runtime revision mismatch')
    else:
        check(Path.cwd()==REPO, 'wrong checkout')
    check(not read('git','status','--porcelain'), 'clean checkout required')
    check(read('/usr/sbin/sysctl','-n','machdep.cpu.brand_string')=='Apple M5', 'M5 required')
    check(int(read('/usr/sbin/sysctl','-n','hw.memsize'))==32*2**30, 'unexpected memory')
    revision = (args.build/'revision').read_text().strip()
    subprocess.run(['git','diff','--exit-code',revision,'HEAD','--','.',':(exclude)Comni/**'],check=True)
    check((args.models/ORIGINAL).stat().st_size==21_166_255_008, 'standard model size')
    check((args.models/PACKED).stat().st_size==21_166_682_112, 'packed model size')
    check((args.build/'original.sha256').read_text().split()[0]=='9ecf91e814d7e9adc64325b1b65f8628a9b1bb8da4f61a92869ca7489bfd888e', 'standard checksum')
    check((args.build/'packed.sha256').read_text().split()[0]=='6eccf1164f72df2f0cc57fc5e794d5c459baeecac7dd6cbcda12637800d65598', 'packed checksum')
    check('OK: 653 byte-identical' in (args.build/'verify.log').read_text(), 'model verification')
    with (args.build/'active.lock').open('a') as lock, tempfile.TemporaryDirectory(dir=args.build) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run(['shasum','-a','256','-c','binaries.sha256'],cwd=args.build,check=True)
        args.helper = None
        if args.cold or args.group == 'pilot':
            args.files = file_ids(args)
            args.helper = Path(tmp)/'cache-pages'
            src = Path(__file__).resolve().with_name('cache-pages.c')
            subprocess.run(['/usr/bin/cc', '-O2', '-Wall', '-Wextra', '-Werror', str(src), '-o', str(args.helper)],
                           env=CLEAN, check=True)
        for attempt in (1,2):
            folder = args.output/f'{args.group}-{attempt}'
            folder.mkdir(exist_ok=False)
            try:
                initial = stable()
                print(now(),folder.name,initial,flush=True)
                run(args,folder,initial)
            except MemoryStop as e:
                (folder/'error.txt').write_text(str(e)+'\n')
                print(now(),e,flush=True)
                if attempt==2:
                    raise
                time.sleep(60)
                continue
            except Exception as e:
                (folder/'error.txt').write_text(str(e)+'\n')
                raise
            (folder/'complete').write_text(now()+'\n')
            print(now(),folder.name,'complete',flush=True)
            break


if __name__=='__main__':
    main()
