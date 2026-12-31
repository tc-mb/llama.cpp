"""M5 single-budget comparison. Reuse the frozen driver for pressure, I/O and timing only."""
import argparse
import concurrent.futures
import contextlib
import fcntl
import json
import plistlib
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path.home() / "experiments"
HARNESS = ROOT / "les-harness23-1229"
SUPPORT = HARNESS / "Comni/bench/les-m5-direct"
OLD = "fbd90035596f5a6443a227466c0f2c8f10130f2c"
if subprocess.check_output(["git", "-C", str(HARNESS), "rev-parse", "HEAD"], text=True).strip() != OLD:
    raise RuntimeError("different support code")
if subprocess.check_output(["git", "-C", str(HARNESS), "status", "--porcelain"]):
    raise RuntimeError("dirty support code")
sys.path.insert(0, str(SUPPORT))
import run as bench
from run import check, read, sha, now
from tiers import plan, start, dump, CASES, MANIFEST

REVISIONS = {
    "official": "e7cf044795a45a80a7882f2399a462ab7135e521",
    "combined": "f28db015ac04c57ecf2be3aef7de5a6b27c4f70c",
    "les": "ff731d13cab3397af4a14967f67c5414a4ec6de7",
    "les3": "f7de62fe4548d6c04cf1d7367c3928df6c4ca66a",
}
# Each set of four orders balances position and the preceding process.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
ENTRY = plan(4096)
LES_PAIR = {'les': '4cc9c1bd8125bb0f06145f22c7698a79f9173738', 'les-fixed': 'a14a9894a0549af7ef5166117469aea1fe448689'}
MERGED = '67e516c0c3ebb7c94574e68324871aeeff6ac8a2'
P0 = '204e9e10e0c884dd0598f60fd708b37dde1d95ed'
P0_BINARIES = '9a9cfd3be689b77b9922bbc441c8559e23316f9f5238706a71cefce405e36aa3'
CONTEXT = 'c030ae7580d961abf2c99fa8577be5cd8a93e24d'
UNIFIED = 'c36fe0ebfc3cb58c4a656be7ef52ab6c98d0f246'
BASELINES = {
    CONTEXT: ('lesctxfinal.GLtdYsjU', '508bd810d5d2b757f342e3f914ce20665a4c1ea75b804790443b0f6b39d97759'),
    UNIFIED: ('lesufinal.14Foo0Fb', 'e8d018a41c4c1ecae0234569c9a795b2ffa7f29fd8df1a384be57a3d21548551'),
}
UPDATE = {'les': LES_PAIR['les-fixed'], 'les-updated': MERGED, 'official-updated': MERGED}


def blocks():
    for i, case in enumerate(CASES):
        for r in range(6):
            order = ORDERS[(r - 1 + i) % 4] if r else (0, 1, 2, 3)
            yield case, r, tuple(list(REVISIONS)[j] for j in order)


def cache_blocks(buffered):
    # One short slot-map lookup and one prompt with eight full 512-token batches.
    labels = ['official', 'combined', 'official-mmap', 'combined-mmap']
    if buffered:
        labels.extend(['official-buffered', 'combined-buffered'])
    n = len(labels)
    order = (0, 1, 5, 2, 4, 3) if buffered else ORDERS[0]
    for i, case in enumerate(('t8', 'long_4k')):
        for r in range(6):
            yield case, r, tuple(labels[(k + r + 3*i) % n] for k in order)


def les_cache_blocks(fixed=False, rounds=3):
    for i, case in enumerate(('t8', 'long_4k')):
        for r in range(rounds + 1 if fixed else 6):
            order = tuple(LES_PAIR) if fixed else ('les', 'les-cached')
            yield case, r, order[::-1] if (r+i) % 2 else order


def update_blocks(rounds=3, reverse_4k=False):
    for case, r, order in les_cache_blocks(True, rounds):
        if reverse_4k and case == 'long_4k':
            order = order[::-1]
        yield case, r, tuple('les-updated' if label == 'les-fixed' else label for label in order)
    # Smoke-test the official cache in the same binary. Keep these runs out of the timing pairs.
    for case in ('t8', 'long_4k'):
        yield case, 0, ('official-updated',)


def suite_blocks(suite, case, reverse=False):
    # Preserve the lead arm of each original LES pair, including the warmup.
    for prompt, r, order in update_blocks(6):
        if prompt == case and len(order) == 2:
            if reverse:
                order = order[::-1]
            yield prompt, r, tuple(label.replace('les', suite) for label in order)


def check_window_layout(log, revision):
    if revision == MERGED:
        # feat logs base width * layers, leaving out overrides and reserved prefetch slots.
        check('4 groups (family x quant), 4093.17 MiB resident; 120 prefill windows, 120 decode windows' in log
              and 'x 40 layers = 1560 slots (' in log
              and len(ENTRY['widths']) == 40 and sum(w + 8 for w in ENTRY['widths']) == 1900, 'feat layout')
        return
    check(('4 groups, 4093.17 MiB resident; 120 prefill windows, 120 decode windows' in log or
           '4 groups, 4093.17 MiB planned; 120 projection views, decode windows' in log) and
          'x 40 layers = 1900 slots including prefetch' in log, 'LES layout')


def check_suite(log, result, suite, case, revision):
    reallocs = re.search(r'graph reallocs =\s+(\d+)\s+/\s+(\d+)', log)
    check(reallocs and int(reallocs[2]) == 0, 'graph size changed')
    if suite == 'official':
        check(result['mc_hits'] > 0 and result['mc_misses'] > 0, 'missing cache activity')
        for q in ('q4_K', 'q6_K'):
            check(re.search(r'20 layers, ' + q + r':\s+1126 slots', log), 'official group ' + q)
    else:
        check(int(reallocs[1]) == 0, 'unexpected LES reallocation')
        check_window_layout(log, revision)
        check(result['published'] >= result['pf_used'] > 0 and result['les_read_mib'] > 0, 'LES reads')
        if case == 'long_4k':
            batches = re.findall(r'\[les\] prefill #(\d+) tok=512 .*?pread_wall=[\d.]+ms .*?bytes=[\d.]+MiB', log)
            check({'2', '3', '4', '8'} <= set(batches), 'missing 4K prefill counters')


def validate(log, arm, case, openmp, mmap=False, les_cached=False, standard_les=False):
    check(('OPENMP = 1' in log) == openmp, 'unexpected OpenMP runtime setting')
    check(('libomp.dylib' in log) == openmp, 'unexpected OpenMP library')
    if openmp:
        check(str(Path.home()/'.local/libomp/lib/libomp.dylib') in log, 'wrong OpenMP path')
    for marker in ('MTL0 (Apple M5)', 'offloaded 41/41', 'n_threads = 4 (n_threads_batch = 4)',
                   'MTL : EMBED_LIBRARY = 1'):
        check(marker in log, 'missing ' + marker)
    times = re.findall(r'common_perf_print:\s+(?:prompt )?eval time\s*=\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs)', log)
    check(len(times) == 2 and [int(n) for _, n in times] == [CASES[case], 127], 'invalid eval counts')
    pp, tg = [1000*int(n)/float(ms) for ms,n in times]
    result = dict(pp=pp, tg=tg, tokens=CASES[case], steps=127, prefill_ms=float(times[0][0]),
                  decode_ms=float(times[1][0]),
                  load_ms=float(re.search(r'common_perf_print:\s+load time\s*=\s*([\d.]+) ms', log)[1]))
    result.update(validate_cache(log, arm, mmap, les_cached, standard_les))
    return result


def validate_cache(log, arm, mmap=False, les_cached=False, standard_les=False):
    les = arm.startswith('les')
    result = {}
    check(not re.search(r'fall(?:ing )?back to shared bank|F_NOCACHE .*failed|failed to set F_NOCACHE|out of memory|'
                        r'MTL0_Private|use shared buffers\s*=\s*false|'
                        r'MoE host cache size =|fallback experts =|early commits =|decode-profile:', log, re.I),
          'unexpected path')
    if arm == 'plain':
        check(not re.search(r'MoE cache size =|MoE slot bank|moe_cache_reader:|lookahead-prefetch:|'
                            r'pack_layers=|host experts|llama_moe_cache:', log, re.I), 'cache active')
        return dict(mib=0, reader='default')
    if not les:
        check(not re.search(r'direct I/O read failed|disabled after a failed read|no direct I/O for|no pinned buffer for|'
                            r'direct I/O is not used|MoE cache budget is too small|lookahead-prefetch:|pack_layers=', log, re.I),
              'direct I/O fallback or LES active')
        direct = '8 threads, direct to device (2 MiB chunks)'
        staged = '8 threads, 32 pinned slots of 2 MiB per device'
        if mmap:
            check('direct I/O off (LLAMA_MOE_CACHE_DIRECT_IO)' in log and
                  'moe_cache_reader:' not in log and 'llama_moe_cache: direct I/O:' not in log,
                  'unexpected reader for mmap')
        else:
            check((direct in log) == (arm == 'combined') and (staged in log) == (arm == 'official'), 'reader path')
            check('direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)' in log and
                  'reading the uploaded experts with direct I/O' in log, 'reader disabled')
        for marker in ('18600.00 MiB of host experts', '0% of the misses on the CPU'):
            check(marker in log, 'missing '+marker)
        cache = re.search(r'MTL0 MoE cache size =\s*([\d.]+) MiB', log)
        warm = re.search(r'populated (\d+)/(\d+) MoE cache slots', log)
        amount = re.search(r'llama_moe_cache: direct I/O: ([\d.]+) MiB read', log)
        info = re.search(r'ubatch <= 8: hits = (\d+), misses = (\d+) \(0 on the CPU\), hit rate = ([\d.]+)%', log)
        check(warm and warm[1] == warm[2] and int(warm[1]) > 0 and info and cache, 'cache inactive')
        check(mmap or (amount and float(amount[1]) > 0), 'missing reader bytes')
        result.update(mib=float(cache[1]), mc_slots=int(warm[1]), mc_hits=int(info[1]), mc_misses=int(info[2]),
                      mc_hit_pct=float(info[3]), mc_read_mib=None if mmap else float(amount[1]),
                      reader='mmap' if mmap else ('direct' if arm=='combined' else 'staged'))
    else:
        check('MoE cache size =' not in log and 'moe_cache_reader:' not in log, 'cache conflict')
        prefix = ' '.join(f'{i}:{w+8}' for i, w in enumerate(ENTRY['widths'][:6]))
        policy = 'page cache' if les_cached else 'bypass (F_NOCACHE=1)'
        check(set(re.findall(r'experts page cache policy: ([^\n]+)', log)) == {policy}, 'LES file cache policy')
        if standard_les:
            check('pack_layers=' not in log and 'init gguf_layers=40 bank=256' in log, 'standard GGUF slot path')
            check('lazy read enabled' in log, 'missing lazy expert mapping')
        else:
            check('pack_layers=40/40 bank=256' in log and 'preadv=on' in log, 'packed slot path')
        for marker in (
                       '40 layers bound decode tensors', 'on cache=39 + prefetch=8 slots/layer (unified LRU)',
                       'prefill-resident: on up to 32 ', 'lookahead-prefetch: on depth=8 read=8 window=on',
                       'layer widths on', 'per-layer widths on', '(first MoE layers ' + prefix + ' '):
            check(marker in log, 'missing ' + marker)
        slot = re.search(r'MoE slot bank .*? ([\d.]+) MiB (?:resident; .*?decode windows \(|planned; \d+ projection views, decode windows )c=(\d+),', log)
        look = re.search(r'lookahead-prefetch: armed=[^\n]+', log)
        bank = re.search(r'decode-bank-l0: hits=(\d+) loads=(\d+)', log)
        total = re.search(r'total\[final\]: miss=(\d+) bytes=([\d.]+) MiB pread=(\d+)ms', log)
        adapt = re.search(r'decode-adapt: busy=(\d+) idle=(\d+)', log)
        boosts = re.search(r'decode-reuse: boosted=(\d+)', log)
        check(slot and int(slot[2]) == 39 and look and bank and int(bank[1]) > 0 and total, 'LES counters')
        check(adapt and boosts and int(adapt[1]) and int(boosts[1]), 'inactive LES optimizations')
        counters = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', look[0])}
        check(counters['published'] > 0 and counters['pf_used'] > 0, 'no consumed prefetch')
        result.update(mib=float(slot[1]), bank_hits=int(bank[1]), bank_loads=int(bank[2]), les_read_mib=float(total[2]),
                      main_miss=counters['miss_pred']+counters['miss_unpred'], busy=int(adapt[1]), idle=int(adapt[2]),
                      boosts=int(boosts[1]), reader='les', **counters)
    check(abs(result['mib'] - ENTRY['les' if les else 'official']) < 0.006, 'unexpected allocation')
    return result


def sample_drive(log, stop):
    samples = []
    while True:
        t0 = time.monotonic_ns()
        size = log.stat().st_size if log.exists() else 0
        data = subprocess.check_output(['/usr/sbin/ioreg', '-a', '-r', '-c', 'IOBlockStorageDriver', '-d', '2'],
                                       env=bench.CLEAN, timeout=5)
        t1 = time.monotonic_ns()
        drive, = [r['Statistics'] for r in plistlib.loads(data)
                  if any('APPLE SSD' in c.get('IORegistryEntryName', '') for c in r.get('IORegistryEntryChildren', []))]
        samples.append(dict(t0=t0, t1=t1, time=now(), log_bytes=size,
                            read=drive['Bytes (Read)'], ops=drive['Operations (Read)'], ticks=drive['Total Time (Read)'],
                            write=drive['Bytes (Write)'], errors=drive['Errors (Read)'], retries=drive['Retries (Read)']))
        if stop.wait(0.25):
            return samples


@contextlib.contextmanager
def trace_drive(folder, label):
    stop = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(sample_drive, folder/(label+'.log'), stop)
        try:
            yield
        finally:
            stop.set()
        samples = task.result()
        dump(folder/(label+'.drive.json'), samples)
        check(len(samples) >= 3 and samples[-1]['ticks'] > samples[0]['ticks'], 'missing SSD samples')


def launch(args, folder, case, r, label, initial, standard_les=False, bin_dir=None):
    arm, _, mode = label.partition('-')
    mmap = mode == 'mmap'
    root = args.buffered if mode == 'buffered' else (args.coverage or args.build)
    if mode == 'fixed':
        root = args.les_fix
    if mode == 'updated':
        root = args.les_update
    les = arm.startswith('les')
    entry = ENTRY
    if bin_dir is None:
        bin_dir = root/('les' if args.les_update else 'official' if arm == 'plain' else arm)/'build/bin'
    exe = bin_dir/'llama-completion'
    model = args.models/(bench.PACKED if (les and not standard_les) or arm == 'packed' else bench.ORIGINAL)
    prompt = args.inputs/(case+'.txt')
    target = args.manifest['expected'][case]
    check(sha(prompt) == args.manifest['input'][prompt.name], 'prompt changed')
    libraries = f'{bin_dir}:{Path.home()}/.local/libomp/lib' if args.openmp else str(bin_dir)
    cmd = [f'DYLD_LIBRARY_PATH={libraries}', 'DYLD_PRINT_LIBRARIES=1', 'GGML_METAL_SHARED_BUFFERS_ENABLE=1']
    if args.coverage:
        cmd += [f'LLVM_PROFILE_FILE={folder}/paths-%m.profraw']
    if les:
        env = ','.join(f'{i}:{w}' for i, w in enumerate(entry['widths']))
        cmd += ['LLAMA_MOE_F_NOCACHE='+str(int(mode != 'cached')), 'LLAMA_MOE_IO_PRIORITY=1', 'LLAMA_MOE_ADAPT_READ=1',
                'LLAMA_MOE_RETAIN_REUSE=1', 'LLAMA_MOE_LAYER_WINDOWS='+env]
    elif arm != 'plain':
        cmd += ['LLAMA_MOE_CACHE_DIRECT_IO=0' if mmap else 'LLAMA_MOE_CACHE_DIRECT_IO=1']
    if args.trace_4k:
        cmd.append('LLAMA_MOE_LOG_EVERY_STEP=1')
    cmd += [str(exe), '-m', str(model), '-f', str(prompt), '-no-cnv', '-n', '128', '--ignore-eos',
            '--temp', '0', '-s', '42', '--fit', 'off', '-c', '8192' if case=='long_4k' else '4096',
            '-b', '512', '-ub', '512', '-t', '4', '-tb', '4', '-ngl', '99', '--perf', '-lv', str(getattr(args, 'verbosity', 4)), '-nr']
    if les:
        cmd += ['--moe-slot-bank', '256', '--moe-decode-window', '39', '--moe-prefill-resident', '32']
    elif arm != 'plain':
        cmd += ['-cmoe', '-lm', 'mmap', '--moe-cache-mib', '4096',
                '--moe-cache-cpu-share', '0', '--moe-cache-host-mib', '0']
    revision = args.pair[label] if args.pair else REVISIONS[arm]
    meta = dict(revision=revision, arm=arm, case=case, round=r, plan=entry, expected=target,
                input_hash=sha(prompt), binary=sha(exe), library=sha(bin_dir/'libllama.dylib'),
                cpu=sha(bin_dir/'libggml-cpu.dylib'), metal=sha(bin_dir/'libggml-metal.dylib'))
    if args.cache_test or args.les_cache_test or args.pair:
        meta['f_nocache'] = None if mmap or arm == 'plain' else int(mode not in ('buffered', 'cached'))
    meta['cache'] = bench.prepare_cache(args, folder, label, True, initial)
    with trace_drive(folder, label) if args.trace_4k else contextlib.nullcontext():
        result = bench.measure(folder, label, cmd, initial, meta, limit=entry['limit'])
    result['post_cache'] = bench.cache_action(args, 'inspect')
    bench.guard(bench.memory(), initial)
    check(result['sha'] == target, 'output differs from frozen reference '+case+' '+arm)
    log = (folder/(label+'.log')).read_text(errors='replace')
    for part in ('llama-completion', 'libllama.', 'libggml-metal.', 'libggml-cpu.', 'libllama-completion-impl.'):
        check(str(bin_dir/part) in log, 'unexpected path '+part)
    check(meta['library'] == sha(bin_dir/'libllama.dylib'), 'libraries')
    perf = (folder/(label+'.time')).read_text()
    result['rss'] = int(re.search(r'(\d+)\s+maximum resident set size', perf)[1])/2**20
    result['involuntary'] = int(re.search(r'(\d+)\s+involuntary context switches', perf)[1])
    result['voluntary'] = int(re.search(r'(\d+)\s+voluntary context switches', perf)[1])
    result['user_s'], result['sys_s'] = map(float, re.search(r'([\d.]+) user\s+([\d.]+) sys', perf).groups())
    result.update(validate(log, 'combined' if arm == 'packed' else arm, case, args.openmp, mmap, mode == 'cached', standard_les))
    if args.cache_test or args.les_cache_test or args.pair:
        result.update(f_nocache=meta['f_nocache'], label=label)
    if args.cache_test or (args.les_update and not les and arm != 'plain'):
        check(result['mc_slots'] == 2252, 'unexpected slot count')
    if args.suite or (args.trace_4k and args.refactor_base == UNIFIED):
        check_suite(log, result, arm, case, revision)
    result.update(case=case, arm=arm, round=r, budget=0 if arm == 'plain' else 4096, limit=8192,
                  diagnostic=bool(args.coverage or mode=='buffered' or args.p0_control or args.trace_4k))
    dump(folder/(label+'.json'), result)
    print(now(), folder.name, label, 'pp=%.2f tg=%.2f peak=%.1f rss=%.1f allocated=%.2f' %
          tuple(result[k] for k in ('pp','tg','peak','rss','mib')), flush=True)
    return result


def run(args):
    todo = [('t8', 0, ('combined',))] if args.coverage else list(blocks())
    if args.suite:
        todo = list(suite_blocks(args.suite, args.case, args.reverse_suite))
    elif args.trace_4k:
        # Warm up once. The six formal pairs use a frozen balanced shuffle.
        pair = ('les', 'les-updated')
        todo = [('long_4k', r, pair[::-1] if reverse else pair)
                for r, reverse in enumerate((1, 0, 0, 1, 1, 0, 1))]
    elif args.p0_control:
        # Match the long_4k order in update_blocks, including the warmup.
        todo = [('long_4k', r, ('les-a', 'les-b') if r % 2 else ('les-b', 'les-a')) for r in range(7)]
    elif args.cache_test:
        todo = list(cache_blocks(args.buffered))
    elif args.les_update:
        todo = list(update_blocks(6 if args.refactor else 3, reverse_4k=args.reverse_4k))
    elif args.les_cache_test or args.les_fix:
        todo = list(les_cache_blocks(bool(args.les_fix)))
    check(0 <= args.start < len(todo), 'start offset')
    args.calibrations = 0
    initial = start(args)
    for index, (case, r, order) in enumerate(todo):
        if index < args.start:
            continue
        for attempt in (1, 2, 3):
            folder = args.output/f'{index:03d}.{case}.r{r}.4096.a{attempt}'
            folder.mkdir()
            print(now(), folder.name, order, flush=True)
            try:
                data = [launch(args, folder, case, r, arm, initial) for arm in order]
                check(len({d['sha'] for d in data}) == 1, 'output mismatch')
                sizes = [d['mib'] for d in data]
                check(max(sizes) / min(sizes) < 1.01, 'allocation mismatch')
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
    p.add_argument('build', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--coverage', type=Path)
    p.add_argument('--openmp', action='store_true')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--p0-control', action='store_true', help='run six balanced 4K pairs on the same archived P0 executable')
    group.add_argument('--cache-test', action='store_true', help='compare official readers against mmap')
    group.add_argument('--les-cache-test', action='store_true', help='compare both LES file cache policies')
    group.add_argument('--les-fix', type=Path, help='compare the original and fixed LES builds with F_NOCACHE=1')
    group.add_argument('--les-update', type=Path, help='compare LES before and after merging master and check the official cache')
    p.add_argument('--refactor-base', metavar='COMMIT', help='use a verified descendant of the merged tree as the baseline')
    p.add_argument('--refactor', metavar='COMMIT', help='pair a refactor of the merged LES tree with its baseline (six balanced trials)')
    p.add_argument('--suite', choices=('les', 'official'), help='run one isolated cache comparison against an archived baseline')
    p.add_argument('--reverse-suite', action='store_true', help='reverse both arms of every --suite pair, including warmup')
    p.add_argument('--case', choices=('t8', 'long_4k'), help='prompt for --suite, one warmup pair and six measured pairs')
    p.add_argument('--reverse-4k', action='store_true', help='reverse each 4K refactor pair, keeping the short lead-in unchanged')
    p.add_argument('--trace-4k', action='store_true', help='diagnose 4K pairs with per-step logs and SSD driver counters')
    p.add_argument('--buffered', type=Path, help='also compare diagnostic builds with F_NOCACHE=0')
    p.add_argument('--start', type=int, default=0)
    args = p.parse_args()
    check(not args.buffered or args.cache_test, 'buffered requires cache-test')
    args.pair = UPDATE if args.les_update else LES_PAIR if args.les_fix else None
    if args.p0_control:
        check(args.start == 0, 'run the complete P0 control including warmup')
        args.pair = {'les-a': P0, 'les-b': P0}
    check(not args.refactor_base or args.refactor, '--refactor-base requires --refactor')
    check(bool(args.suite) == bool(args.case), 'use --suite and --case together')
    check(not args.reverse_suite or args.suite, '--reverse-suite requires --suite')
    archived = bool(args.suite) or args.refactor_base == UNIFIED
    if archived:
        check(args.refactor and args.refactor_base in BASELINES, 'expected --refactor and an archived --refactor-base')
        directory, binaries = BASELINES[args.refactor_base]
        check(args.build == ROOT/directory, 'wrong baseline directory, expected '+directory)
    if args.suite:
        check(not args.trace_4k and not args.reverse_4k and args.start == 0, 'suite requires a full standard run')
    check(not args.reverse_4k or (args.refactor and args.start == 0), '--reverse-4k requires a full --refactor run')
    check(not args.trace_4k or (args.refactor and not args.reverse_4k and args.start == 0),
          '--trace-4k requires a separate --refactor run with warmup')
    if args.refactor:
        base = args.refactor_base or MERGED
        check(args.les_update and re.fullmatch('[0-9a-f]{40}', args.refactor) and
              re.fullmatch('[0-9a-f]{40}', base) and args.refactor != base, 'expected --les-update and distinct full commit IDs')
        args.pair = {'les': base, 'les-updated': args.refactor, 'official-updated': args.refactor}
        if args.suite:
            args.pair = {args.suite: base, args.suite+'-updated': args.refactor}
        if args.trace_4k:
            del args.pair['official-updated']
    cache_test = args.cache_test or args.les_cache_test or bool(args.pair)
    check(not cache_test or (args.openmp and not args.coverage), 'cache test requires OpenMP and no coverage')
    args.inputs = ROOT/'les-inputs-20261228'
    args.models = ROOT/'models'
    check(Path.cwd() == ROOT/'mc3-bench' and not read('git','status','--porcelain'), 'benchmark checkout')
    check(read('sysctl','-n','machdep.cpu.brand_string') == 'Apple M5', 'wrong CPU')
    check(read('sysctl','-n','hw.memsize') == '34359738368', 'wrong memory')
    check((args.build/'exit-code').read_text().strip() == '0', 'incomplete build')
    check(sha(args.inputs/'manifest.json') == MANIFEST, 'frozen inputs')
    args.manifest = json.loads((args.inputs/'manifest.json').read_text())
    args.files = bench.file_ids(args)
    check([item[2] for item in args.files.values()] == [21166255008,21166682112], 'model sizes')
    les = (args.les_update or args.build)/'les'
    check('OK: 653 byte-identical' in (les/'verify.log').read_text(), 'weight verification')
    for name, value in [('original','9ecf91e814d7e9adc64325b1b65f8628a9b1bb8da4f61a92869ca7489bfd888e'),
                        ('packed','6eccf1164f72df2f0cc57fc5e794d5c459baeecac7dd6cbcda12637800d65598')]:
        check((les/(name+'.sha256')).read_text().split()[0] == value, name+' checksum')
    with (args.build/'active.lock').open('a') as lock, contextlib.ExitStack() as locks:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if archived:
            candidate_lock = locks.enter_context((args.les_update/'active.lock').open('a'))
            fcntl.flock(candidate_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            check(subprocess.run(['pgrep', '-x', 'context-check']).returncode == 1, 'context check running')
            check(sha(args.build/'les/binaries.sha256') == binaries, 'different baseline binaries')
        args.helper = args.output/'cache-pages'
        check(not args.helper.exists() and not (args.output/'metadata.json').exists(), 'use a new output directory')
        arms = ('official', 'combined') if args.cache_test else tuple(REVISIONS)
        if args.les_cache_test or args.pair:
            arms = ('les',)
        builds = [(args.build, arm) for arm in arms]
        if args.pair and not args.p0_control:
            candidate = args.les_update or args.les_fix
            check((candidate/'exit-code').read_text().strip() == '0', 'incomplete candidate build')
            builds.append((candidate, 'les'))
        if args.buffered:
            check((args.buffered/'exit-code').read_text().strip() == '0', 'incomplete diagnostic build')
            builds.extend((args.buffered, arm) for arm in arms)
        if args.coverage:
            check((args.coverage/'exit-code').read_text().strip() == '0', 'incomplete coverage build')
            builds.append((args.coverage, 'combined'))
        for root, arm in builds:
            repo = ROOT/('mc3-'+arm)
            d = root/arm
            expected, ref = REVISIONS[arm], 'HEAD'
            if args.pair:
                repo = ROOT/'les-stable23-1229'
                if args.p0_control:
                    expected = ref = P0
                    check(sha(d/'binaries.sha256') == P0_BINARIES, 'different P0 binaries')
                    check(read('git','-C',str(repo),'rev-parse',P0+'^') == MERGED, 'wrong P0 parent')
                    check((d/'tree').read_text().strip() == read('git','-C',str(repo),'rev-parse',P0+'^{tree}'), 'wrong P0 tree')
                    check(read('git','-C',str(repo),'rev-parse',MERGED+'^2') == '2342220a621866a309498e003a894d5083ec8909', 'wrong upstream')
                elif args.refactor:
                    ref = 'HEAD' if root == candidate else base
                    expected = args.refactor if root == candidate else base
                else:
                    ref = 'HEAD' if root == candidate else 'HEAD^1'
                    expected = args.pair['les'] if root == args.build else args.pair['les-updated' if args.les_update else 'les-fixed']
                if args.les_update:
                    if args.refactor:
                        for parent, child in ((MERGED, base), (base, 'HEAD')):
                            check(read('git','-C',str(repo),'merge-base',parent,child) == parent, 'unexpected refactor base')
                        if archived:
                            check((d/'parents').read_text().strip() == read('git','-C',str(repo),'rev-parse',ref+'^1'), 'parent mismatch')
                            for record in ('original.sha256', 'packed.sha256', 'verify.log'):
                                check((d/record).read_bytes() == (les/record).read_bytes(), 'weight verification mismatch '+record)
                        if ref != MERGED or (d/'tree').exists():
                            check((d/'tree').read_text().strip() == read('git','-C',str(repo),'rev-parse',ref+'^{tree}'), 'tree mismatch')
                    upstream = MERGED+'^2' if args.refactor else 'HEAD^2'
                    check(read('git','-C',str(repo),'rev-parse',upstream) == '2342220a621866a309498e003a894d5083ec8909', 'wrong upstream')
                if args.refactor or root == (args.les_update or args.build):
                    objects = [read('git','-C',str(repo),'rev-parse',ref+':'+p) for p in
                               ('src/llama-moe-slot.cpp','src/llama-moe-slot.h','src/models/qwen35moe.cpp')]
                    check((d/'source-objects').read_text().split() == objects, 'original source mismatch')
            check((d/'revision').read_text().strip() == expected == read('git','-C',str(repo),'rev-parse',ref),
                  'revision '+arm)
            check(not read('git','-C',str(repo),'status','--porcelain'), 'dirty runtime checkout')
            subprocess.run(['shasum','-a','256','-c','binaries.sha256'],cwd=d,check=True)
            config = (d/'build/CMakeCache.txt').read_text()
            mode = 'ON' if args.openmp else 'OFF'
            for key in ('CMAKE_BUILD_TYPE:STRING=Release', 'GGML_OPENMP_ENABLED:INTERNAL='+mode,
                        'GGML_OPENMP:BOOL='+mode,
                        'GGML_METAL:BOOL=ON', 'GGML_METAL_EMBED_LIBRARY:BOOL=ON'):
                check(key in config, 'wrong build flag ' + key)
            if args.les_fix and root == args.build:
                commands = (d/'build/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make').read_text()
            else:
                commands = (d/'build/compile_commands.json').read_text()
            if args.cache_test:
                src = repo/'src/llama-moe-cache.cpp'
                original = src.read_bytes()
                check(original.count(b'F_NOCACHE, 1') == 1, 'unexpected stock cache policy')
                if root == args.buffered:
                    src = d/'build/src/llama-moe-cache.cpp'
                    check(src.read_bytes() == original.replace(b'F_NOCACHE, 1', b'F_NOCACHE, 0'),
                          'unexpected diagnostic change')
                inputs = [c['file'] for c in json.loads(commands) if c['file'].endswith('/llama-moe-cache.cpp')]
                check(inputs == [str(src)], 'wrong reader source')
            check(('GGML_USE_OPENMP' in commands) == args.openmp, 'OpenMP compiler flags')
            check(('libomp.dylib' in read('otool','-L',str(d/'build/bin/libggml-cpu.dylib'))) == args.openmp,
                  'OpenMP linkage')
            check(('-fcoverage-mapping' in commands) == (root == args.coverage), 'profile mix-up')
        subprocess.run(['/usr/bin/cc','-O2','-Wall','-Wextra','-Werror',str(SUPPORT/'cache-pages.c'),
                        '-o',str(args.helper)], env=bench.CLEAN, check=True)
        paired_cases = ('long_4k',) if args.p0_control or args.trace_4k else ('t8', 'long_4k')
        if args.suite:
            paired_cases = (args.case,)
        dump(args.output/'metadata.json', dict(start=args.start, build=str(args.build), manifest=MANIFEST,
             harness=read('git','rev-parse','HEAD'), revisions=args.pair or {a: REVISIONS[a] for a in arms},
             updated_build=str(args.les_update or ''), suite=args.suite, reverse_suite=args.reverse_suite,
             fixed_build=str(args.les_fix or ''), files=args.files,
             cases={k: CASES[k] for k in paired_cases} if cache_test else CASES,
             p0_control=args.p0_control, reverse_4k=args.reverse_4k, trace_4k=args.trace_4k,
             cache_test=args.cache_test, les_cache_test=args.les_cache_test, buffered=str(args.buffered or ''),
             budget=ENTRY, support=OLD, os=read('sw_vers','-productVersion'), coverage=str(args.coverage or ''),
             cache_probe=sha(args.helper), openmp=args.openmp, time=now()))
        run(args)
        print(now(), 'COMPLETE', flush=True)


if __name__ == '__main__':
    main()
