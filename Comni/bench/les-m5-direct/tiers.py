"""Compare matched expert budgets on M5. Use separate clean builds for both arms."""
import argparse
import fcntl
import json
import re
import subprocess
import time
from pathlib import Path

import run as bench
from run import check, read, sha, now

REVISIONS = {'les': '4cc9c1bd8125bb0f06145f22c7698a79f9173738',
             'official': '4ce0974e706b419540b3b3e94d08210963761654'}
MANIFEST = 'eadafe3c2cacdb2517ebcd51e56da70fc9cd669e886f4354370afd6ab0f0caaf'
BUDGETS = (1900, 2560, 3300, 4096, 4500, 5370, 6000)
CASES = {'t8': 28, 't7': 69, 't1': 190, 't5': 210, 'long_4k': 4124}
# The two down-projection quantizations have 20 layers each. Use only the
# tensor layout to round the byte budget. No routing information is used.
LARGE = (0, 1, 2, 3, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 35, 36, 37, 38, 39)
SMALL = tuple(i for i in range(40) if i not in LARGE)


def plan(mib):
    check(mib in BUDGETS, 'unknown budget')
    # Each matched pair of slots takes 3.6328125 MiB. Charge the shared
    # prefill bank against LES, then spread the remainder uniformly.
    pair = (3 * 589824 + 2 * 589824 + 860160) / 2**20
    shared = 256 * (3 * 589824 + 860160) / 2**20
    pairs = int(mib // pair)
    mc = pairs * pair
    count = int((mc - shared) // pair)
    widths = [0] * 40
    for group in (LARGE, SMALL):
        for j, il in enumerate(group):
            widths[il] = (j + 1) * count // 20 - j * count // 20 - 8
    les = shared + count * pair
    check(8 <= min(widths) and max(widths) <= min(widths)+1, 'invalid window')
    check(0 <= mc - les <= 0.01 * mc, 'unequal budgets')
    return dict(request=mib, official=mc, les=les, widths=widths,
                limit=10240 if mib in (5370, 6000) else 8192)


def blocks():
    for i, case in enumerate(CASES):
        for r in range(6):
            offset = (i + r - 1) % len(BUDGETS) if r else 0
            for m in BUDGETS[offset:] + BUDGETS[:offset]:
                order = ('official', 'les')
                if r and (i + r + BUDGETS.index(m)) % 2:
                    order = order[::-1]
                yield case, r, m, order


def dump(path, data):
    with path.open('x') as f:
        print(json.dumps(data, indent=2), file=f)


def validate(log, arm, entry, case):
    les = arm == 'les'
    widths = entry['widths']
    c = min(widths)
    key = f'b{c}' if les else 'mc'+str(entry['request'])
    stats = bench.parse(log, key, False, tier_window=c)
    check(stats['tokens'] == CASES[case], 'prompt length')
    check(abs(stats['mib'] - entry[arm]) < 0.006, 'unexpected allocation '+str(stats['mib']))
    check('MoE host cache size =' not in log and 'fallback experts =' not in log, 'host tier')
    check('early commits =' not in log and 'decode-profile:' not in log, 'unexpected profiling')
    if les:
        check('layer widths on)' in log and 'per-layer widths on' in log, 'missing width override')
        prefix = ' '.join(f'{i}:{w+8}' for i, w in enumerate(widths[:6]))
        check('(first MoE layers '+prefix+' ' in log, 'wrong decode widths')
        check('MoE cache size =' not in log, 'cache conflict')
        adapt = re.search(r'decode-adapt: busy=(\d+) idle=(\d+)', log)
        boosts = re.search(r'decode-reuse: boosted=(\d+)', log)
        check(adapt and boosts and int(adapt[1]) and int(boosts[1]), 'inactive LES optimizations')
        stats.update(busy=int(adapt[1]), idle=int(adapt[2]), boosts=int(boosts[1]))
    else:
        check('18600.00 MiB of host experts' in log, 'different expert size')
        check('8 threads, 32 pinned slots of 2 MiB' in log, 'unexpected staging')
        check('MoE cache budget is too small' not in log, 'partial cache')
    times = re.findall(r'common_perf_print:\s+(?:prompt )?eval time\s*=\s*([\d.]+) ms /', log)
    check(len(times) == 2, 'timings')
    stats.update(prefill_ms=float(times[0]), decode_ms=float(times[1]),
                 load_ms=float(re.search(r'common_perf_print:\s+load time\s*=\s*([\d.]+) ms', log)[1]))
    return stats


def launch(args, folder, case, r, entry, arm, initial):
    les = arm == 'les'
    bin_dir = args.build/arm/'build/bin'
    exe = bin_dir/'llama-completion'
    model = args.models/(bench.PACKED if les else bench.ORIGINAL)
    prompt = args.inputs/(case+'.txt')
    target = args.manifest['expected'][case]
    check(sha(prompt) == args.manifest['input'][prompt.name], 'prompt changed')
    cmd = [f'DYLD_LIBRARY_PATH={bin_dir}:{Path.home()}/.local/libomp/lib', 'DYLD_PRINT_LIBRARIES=1']
    if les:
        env = ','.join(f'{i}:{w}' for i, w in enumerate(entry['widths']))
        cmd += ['LLAMA_MOE_F_NOCACHE=1', 'LLAMA_MOE_IO_PRIORITY=1', 'LLAMA_MOE_ADAPT_READ=1',
                'LLAMA_MOE_RETAIN_REUSE=1', 'LLAMA_MOE_LAYER_WINDOWS='+env]
    else:
        cmd += ['LLAMA_MOE_CACHE_DIRECT_IO=1']
    cmd += [str(exe), '-m', str(model), '-f', str(prompt), '-no-cnv', '-n', '128', '--ignore-eos',
            '--temp', '0', '-s', '42', '--fit', 'off', '-c', '8192' if case=='long_4k' else '4096',
            '-b', '512', '-ub', '512', '-t', '4', '-tb', '4', '-ngl', '99', '--perf', '-lv', '4', '-nr']
    if les:
        cmd += ['--moe-slot-bank', '256', '--moe-decode-window', str(min(entry['widths'])),
                '--moe-prefill-resident', '32']
    else:
        cmd += ['-cmoe', '-lm', 'mmap', '--moe-cache-mib', str(entry['request']),
                '--moe-cache-cpu-share', '0', '--moe-cache-host-mib', '0']
    meta = dict(revision=REVISIONS[arm], arm=arm, case=case, round=r, plan=entry, expected=target,
                input_hash=sha(prompt), binary=sha(exe), library=sha(bin_dir/'libllama.dylib'))
    meta['cache'] = bench.prepare_cache(args, folder, arm, True, initial)
    result = bench.measure(folder, arm, cmd, initial, meta, limit=entry['limit'])
    result['post_cache'] = bench.cache_action(args, 'inspect')
    bench.guard(bench.memory(), initial)
    check(result['sha'] == target, 'output differs from frozen reference '+case+' '+arm)
    log = (folder/(arm+'.log')).read_text(errors='replace')
    for part in ('llama-completion', 'libllama.', 'libggml-metal.', 'libggml-cpu.', 'libllama-completion-impl.'):
        check(str(bin_dir/part) in log, 'unexpected path '+part)
    check('libomp.dylib' in log and meta['library'] == sha(bin_dir/'libllama.dylib'), 'libraries')
    perf = (folder/(arm+'.time')).read_text()
    result['rss'] = int(re.search(r'(\d+)\s+maximum resident set size', perf)[1])/2**20
    result.update(validate(log, arm, entry, case))
    result.update(case=case, arm=arm, round=r, budget=entry['request'], limit=entry['limit'])
    dump(folder/(arm+'.json'), result)
    print(now(), folder.name, arm, 'pp=%.2f tg=%.2f peak=%.1f rss=%.1f allocated=%.2f' %
          tuple(result[k] for k in ('pp','tg','peak','rss','mib')), flush=True)
    return result


def start(args):
    initial = bench.stable()
    print(now(), 'stable', initial, flush=True)
    args.calibrations += 1
    folder = args.output/f'probe-{args.calibrations}'
    folder.mkdir()
    bench.calibrate(args, folder, initial)
    return initial


def run(args):
    check(0 <= args.start < len(list(blocks())), 'start offset')
    args.calibrations = 0
    initial = start(args)
    for index, (case, r, m, order) in enumerate(blocks()):
        if index < args.start:
            continue
        for attempt in (1, 2, 3):
            folder = args.output/f'{index:03d}.{case}.r{r}.{m}.a{attempt}'
            folder.mkdir()
            print(now(), folder.name, order, flush=True)
            try:
                data = [launch(args, folder, case, r, plan(m), arm, initial) for arm in order]
                check(data[0]['sha'] == data[1]['sha'], 'unpaired outputs')
                check(abs(data[0]['mib']/data[1]['mib']-1) < 0.01, 'unpaired allocation')
            except bench.MemoryStop as e:
                (folder/'pressure').write_text(str(e)+'\n')
                print(now(), folder.name, e, flush=True)
                if attempt == 3:
                    raise
                time.sleep(60)
                initial = start(args)
                continue
            except Exception as e:
                (folder/'error').write_text(str(e)+'\n')
                raise
            (folder/'complete').write_text(now()+'\n')
            break


def main():
    p = argparse.ArgumentParser()
    for k in ('build', 'models', 'inputs', 'output'):
        p.add_argument(k, type=lambda x: Path(x).resolve())
    p.add_argument('--start', type=int, default=0)
    args = p.parse_args()
    check(Path.cwd() == bench.REPO, 'run from benchmark checkout')
    check(not read('git','status','--porcelain'), 'dirty benchmark checkout')
    check(read('sysctl','-n','machdep.cpu.brand_string')=='Apple M5', 'wrong CPU')
    check(read('sysctl','-n','hw.memsize')=='34359738368', 'wrong memory')
    check((args.build/'exit-code').read_text().strip()=='0', 'incomplete build')
    check(sha(args.inputs/'manifest.json') == MANIFEST, 'frozen inputs')
    args.manifest = json.loads((args.inputs/'manifest.json').read_text())
    args.files = bench.file_ids(args)
    check([item[2] for item in args.files.values()] == [21166255008,21166682112], 'model sizes')
    les = args.build/'les'
    check('OK: 653 byte-identical' in (les/'verify.log').read_text(), 'weight verification')
    for name, value in [('original','9ecf91e814d7e9adc64325b1b65f8628a9b1bb8da4f61a92869ca7489bfd888e'),
                        ('packed','6eccf1164f72df2f0cc57fc5e794d5c459baeecac7dd6cbcda12637800d65598')]:
        check((les/(name+'.sha256')).read_text().split()[0] == value, name+' checksum')
    with (args.build/'active.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.helper = args.output/'cache-pages'
        check(not args.helper.exists() and not (args.output/'metadata.json').exists(), 'use a new output directory')
        for arm, rev in REVISIONS.items():
            repo = Path.home()/'experiments'/('les-stable23-1229' if arm=='les' else 'les-official-1229')
            check((args.build/arm/'revision').read_text().strip() == rev == read('git','-C',str(repo),'rev-parse','HEAD'),
                  'revision '+arm)
            check(not read('git','-C',str(repo),'status','--porcelain'), 'dirty runtime checkout')
            subprocess.run(['shasum','-a','256','-c','binaries.sha256'],cwd=args.build/arm,check=True)
        subprocess.run(['/usr/bin/cc','-O2','-Wall','-Wextra','-Werror','Comni/bench/les-m5-direct/cache-pages.c',
                        '-o',str(args.helper)], env=bench.CLEAN, check=True)
        dump(args.output/'metadata.json', dict(start=args.start, build=str(args.build), manifest=MANIFEST,
             harness=read('git','rev-parse','HEAD'), revisions=REVISIONS, files=args.files, cases=CASES,
             budgets=[plan(m) for m in BUDGETS], os=read('sw_vers','-productVersion'),
             cache_probe=sha(args.helper), time=now()))
        run(args)
        print(now(), 'COMPLETE', flush=True)


if __name__ == '__main__':
    main()
