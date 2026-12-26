"""M6 Metal LES, one model at a time. Call with <series> <rounds> <cases> <arms>."""
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BUILD = REPO / 'build-les2'
ROOT = REPO.parents[2]
V = ROOT / 'v47_proj'
LES = REPO.parent
REFERENCE = ROOT / 'Comni/bench/les-opt-1-race-20261226'
PACK = V / 'models/35a3_hf_v47_mac/LCO-MiniCPM-V-4_7-35B-A3B-Q4_K_M_les.gguf'
series, rounds, cases, arms = sys.argv[1:]
ROUNDS = int(rounds)
CASES = cases.split(',')
ARMS = arms.split(',')
if not all(re.fullmatch('[a-z0-9_-]+', x) for x in [series] + ARMS + CASES):
    raise ValueError('invalid series, case or build')
DIR = BUILD / 'runs' / series
DIR.mkdir(exist_ok=False)
OPTIONS = {
    'ahead': ('study', {'LES_IDLE_AHEAD': '1'}),
    'reuse': ('study', {'LES_REUSE_PENDING': '1'}),
    'metal': ('study', {'LES_METAL_EARLY': '1'}),
    'trim': ('screen', {'LES_TRIM_BUSY': '1'}),
    'cold': ('screen', {'LES_COLD_INSERT': '1'}),
    'norm': ('screen', {'LES_NEXT_NORM': '1'}),
    'view': ('screen', {'LES_NO_CONT': '1'}),
    'shift': ('screen', {'LLAMA_MOE_LAYER_WINDOWS': '0:24,1:60,2:60'}),
    'read4': ('screen', {'LLAMA_MOE_PREFETCH_READ': '4'}),
}
env = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_', 'GGML_', 'DYLD_', 'LES_'))}
env.update(LLAMA_MOE_F_NOCACHE='1')


def read(*args):
    return subprocess.check_output(args, env=env, text=True).strip()


def stamp():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def mem():
    raw = read('/usr/sbin/sysctl', '-n', 'vm.swapusage', 'kern.memorystatus_vm_pressure_level').splitlines()
    vm = read('/usr/bin/vm_stat')
    return {'time': stamp(), 'swap': float(re.search(r'used\s*=\s*([0-9.]+)M', raw[0])[1]),
            'pressure': int(raw[1]),
            **{k: int(re.search(k + r':\s*(\d+)', vm)[1]) for k in ('Swapouts', 'Pageouts')}}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def append(name, row):
    with (DIR / name).open('a') as f:
        print(json.dumps(row, ensure_ascii=False), file=f)


def prompt_path(case):
    if case == 'long_4k':
        return LES / 'LES-BENCH-CASES/long/long_4k.txt'
    return V / 'cases/cases_mtbench_more' / (case[1:] + '.txt')


def monitored(name, cmd, build, extra, expected, exe, prompts):
    def file(ext):
        return DIR / (name + '.' + ext)

    lib = sha(build / 'libllama.dylib')
    check(subprocess.run(['/usr/bin/pgrep', '-x', 'llama-completion|llama-mtmd-cli|llama-server|phases']).returncode == 1,
          'another model running')
    before = mem()
    check(before['pressure'] == 1, 'system pressure before ' + name)
    append('commands.jsonl', {'name': name, 'cmd': cmd,
                             'env': {k: v for k, v in env.items() if k.startswith(('LES_', 'LLAMA_MOE_'))},
                             'options': extra, 'lib': lib, 'exe': sha(exe),
                             'input': [sha(f) for f in prompts], 'metal': sha(build / 'libggml-metal.dylib'),
                             'expected': expected, 'before': before})
    print(stamp(), name, lib[:10], 'start', flush=True)
    t = time.monotonic()
    samples = [before]
    with file('out').open('xb') as out, file('log').open('xb') as log:
        proc = subprocess.Popen(cmd, env={**env, **extra}, stdout=out, stderr=log, start_new_session=True)
        try:
            while True:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
                m = mem()
                samples.append(m)
                check(m['pressure'] == 1 and m['swap'] <= before['swap'] and
                      m['Swapouts'] == before['Swapouts'],
                      f'memory stop {name}: {before} -> {m}')
                check(m['Pageouts'] - before['Pageouts'] < 4096, 'pageout spike ' + name)
                check(time.monotonic() - t < 240, 'timeout ' + name)
                if proc.returncode is not None:
                    break
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            file('mem').write_text(json.dumps(samples, indent=2) + '\n')
    check(proc.returncode == 0, f'rc={proc.returncode} {name}')
    logt = file('log').read_text(errors='replace')
    check(str(build / 'libllama.') in logt and str(BUILD / 'bin/libllama.') not in logt, 'wrong libllama')
    check(str(build / 'libggml-metal.') in logt, 'wrong metal library')
    check(sha(build / 'libllama.dylib') == lib, 'build changed')
    perf = file('time').read_text()
    peak = int(re.search(r'(\d+)\s+peak memory footprint', perf)[1])
    real_s = float(re.search(r'([\d.]+)\s+real', perf)[1])
    check(peak <= 8192 * 2**20, 'footprint')
    return logt, peak, real_s, samples, lib


def transitions(arm):
    prompts = [LES / 'LES-BENCH-CASES/multiturn' / f'mt_turn{n}_{suffix}.txt'
               for n, suffix in enumerate(['t1', 'followup', 't5', 'followup'], start=1)]
    name = 'phases.' + arm
    base = DIR / 'phases.base.out'
    build = BUILD / arm
    exe = BUILD / 'phases'
    cmd = ['/usr/bin/time', '-l', '-o', str(DIR / (name + '.time')),
           '/usr/bin/env', f'DYLD_LIBRARY_PATH={build}', 'DYLD_PRINT_LIBRARIES=1',
           str(exe), str(PACK), *map(str, prompts)]
    expected = sha(base) if arm != 'base' else None
    log, peak, wall, samples, lib = monitored(name, cmd, build, {}, expected, exe, prompts)
    out = DIR / (name + '.out')
    check(len(out.read_text().splitlines()) == 512, 'incomplete output')
    check(out.read_bytes() == base.read_bytes(), 'phase output differs')
    for key in ('pack_layers=40/40', 'bypass (F_NOCACHE=1)', '40 layers bound decode tensors',
                'prefill #4', 'decode #480', 'offloaded 41/41'):
        check(key in log, key + ' @ ' + name)
    if arm in ('both', 'bank', 'final'):
        check('decode-bank-l0:' in log, 'bank not active')
    print(name, sha(out), peak / 2**20, wall, flush=True)


def launch(phase, case, arm):
    name = f'{phase}.c48.{case}.{arm}'

    def file(ext):
        return DIR / (name + '.' + ext)

    check(not file('log').exists(), 'prior incomplete run: ' + name)
    build = BUILD / OPTIONS.get(arm, (arm, {}))[0]
    extra = OPTIONS.get(arm, (arm, {}))[1]
    ref = REFERENCE / f'speed1.c48.{case}.fixed.out'
    expected = sha(ref)
    cmd = ['/usr/bin/time', '-l', '-o', str(file('time')),
           '/usr/bin/env', f'DYLD_LIBRARY_PATH={build}', 'DYLD_PRINT_LIBRARIES=1',
           str(build / 'llama-completion'), '-m', str(PACK),
           '-f', str(prompt_path(case)), '-no-cnv',
           '-n', '128', '--ignore-eos', '--temp', '0', '-s', '42', '--fit', 'off',
           '-c', '8192' if case == 'long_4k' else '4096',
           '-b', '512', '-ub', '512', '-t', '4', '-tb', '4', '-ngl', '99',
           '--perf', '-lv', '4', '-nr',
           '--moe-slot-bank', '256', '--moe-decode-window', '48', '--moe-prefill-resident', '32']
    logt, peak, real_s, samples, lib = monitored(name, cmd, build, extra, expected,
                                                 build / 'llama-completion', [prompt_path(case)])
    before = samples[0]
    check(file('out').read_bytes() == ref.read_bytes(), 'output changed ' + name)
    matches = re.findall(r'common_perf_print:\s+(?:prompt )?eval time\s*=\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs)', logt)
    check(len(matches) == 2, name + ' timings')
    pp, tg = [1000 * int(n) / float(ms) for ms, n in matches]
    check(int(matches[1][1]) == 127 and peak <= 8192 * 2**20, 'decode count / footprint')
    for key in ['4710.75 MiB resident', 'MTL0 (Apple M6)', 'pack_layers=40/40 bank=256', 'preadv=on',
                '40 layers bound decode tensors', 'on cache=48 + prefetch=8 slots/layer',
                'bypass (F_NOCACHE=1)', 'total[final]']:
        check(key in logt, key + ' @ ' + name)
    check(not re.search('fallback to shared bank|F_NOCACHE .*failed', logt), 'bad runtime ' + name)
    lm = re.search(r'lookahead-prefetch: armed=[^\n]*', logt)
    counters = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', lm[0])} if lm else {}
    total = re.search(r'total\[final\]: miss=(\d+) bytes=([\d.]+) MiB pread=(\d+)ms', logt)
    info = dict(name=name, phase=phase, case=case, arm=arm,
                pp=pp, tg=tg, real_s=real_s, peak_mib=peak / 2**20,
                sha256=sha(file('out')), n_tokens=int(matches[0][1]), n_decode=int(matches[1][1]),
                max_pressure=max(s['pressure'] for s in samples),
                swap_delta=round(samples[-1]['swap'] - before['swap'], 2),
                swapouts_delta=samples[-1]['Swapouts'] - before['Swapouts'],
                pageouts_delta=samples[-1]['Pageouts'] - before['Pageouts'],
                **counters)
    bank = re.search(r'decode-bank-l0: hits=(\d+) loads=(\d+)', logt)
    if arm in ('base', 'both', 'final'):
        check('screen: trimmed' not in logt and 'study: far_jobs' not in logt and 'MEASURE layer=' not in logt,
              'unexpected instrumentation')
        check('offloaded 41/41' in logt, 'wrong device')
        if arm == 'base':
            check(not bank, 'base changed')
    if arm == 'shift':
        check('0:32 1:68 2:68' in logt, 'layer windows inactive')
    if arm == 'ahead':
        check(re.search(r'study: far_jobs=[1-9]', logt), 'no two-layer jobs')
    if arm == 'metal':
        check('LES early commit' in logt, 'no early Metal chunks')
    if arm == 'trim':
        check(re.search(r'screen: trimmed=[1-9]', logt), 'no trimming')
    if arm in ('both', 'bank', 'final', 'screen', 'study') or arm in OPTIONS:
        check(bank and int(bank[1]) > 0, 'L0 bank inactive')
    if bank:
        info.update(bank_hits=int(bank[1]), bank_loads=int(bank[2]))
    if total:
        info.update(miss=int(total[1]), read_mib=float(total[2]), pread_ms=int(total[3]))
    info.update(lib=lib, pressure_samples=len(samples))
    file('json').write_text(json.dumps(info, indent=2))
    print('  pp=%.2f tg=%.2f real=%.2f peak=%.1f' % (pp, tg, real_s, peak / 2**20), flush=True)
    return info


if __name__ == '__main__':
    lock = (BUILD / 'runs' / 'active.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(read('/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string') == 'Apple M6', 'M6 required')
    if CASES[0] == 'phases':
        check(ARMS[0] == 'base', 'missing base')
        for arm in ARMS:
            transitions(arm)
        CASES = CASES[1:]
    for case in CASES:
        for i in range(ROUNDS + 1):
            for arm in (ARMS if i == 0 or i % 2 else ARMS[::-1]):
                launch('warm' if not i else f'r{i}', case, arm)
