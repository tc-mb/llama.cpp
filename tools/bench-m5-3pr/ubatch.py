"""M5 correctness probes. The folded four-layer fixture is not a performance measurement."""
import argparse
from pathlib import Path
import re
import subprocess
import sys
import time

from compare import ROOT, ENTRY, bench, check, dump, now, sha, start
from regression import FEAT, CANDIDATE, OFFICIAL, BUILDS, setup
from plain import digest, slice_model

HERE = Path(__file__).resolve().parent
VERSIONS = {'feat': FEAT, 'p01': CANDIDATE}


def build(output, name, path):
    repo = BUILDS[path][0]
    lib = path/'build/bin'
    cmd = ['/usr/bin/clang++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-O2',
           '-I'+str(repo/'include'), '-I'+str(repo/'ggml/include'), str(HERE/'ubatch.cpp'),
           str(lib/'libllama.dylib'), '-Wl,-rpath,'+str(lib), '-o', str(output/('les-ubatch-'+name))]
    if path == OFFICIAL:
        cmd.insert(1, '-DSTANDARD_ONLY')
    if path == FEAT:
        cmd[1:1] = ['-DINSPECT_FEAT', '-I'+str(repo/'src')]
    dump(output/(name+'.build.json'), cmd)
    subprocess.run(cmd, check=True)


def fixture(args, initial, count):
    src = args.models/bench.ORIGINAL
    plain = args.output/'fold.gguf'
    packed = args.output/'fold-les.gguf'
    converter = str(BUILDS[CANDIDATE][0]/'tools/moe/convert_les_gguf.py')
    commands = [
        ('fold', [str(HERE/'ubatch.py'), str(args.output), '--prepare', str(count)]),
        ('pack', [converter, 'pack', '--model', str(plain), '--out', str(packed)]),
        ('verify', [converter, 'verify', '--model', str(plain), '--packed', str(packed)]),
    ]
    for label, cmd in commands:
        result = bench.measure(args.output, label, [sys.executable, '-B', *cmd], initial, dict(source=str(src)))
        dump(args.output/(label+'.json'), result)
        bench.guard(bench.memory(), initial)
    return {p.name:digest(p) for p in (plain, packed)}


def run_one(args, folder, name, mode, case, width, initial, fixtures):
    full = mode in ('sync','single','standard')
    les = mode not in ('plain','standard')
    executable = args.output/('les-ubatch-'+name)
    path = VERSIONS[name]
    binary = path/'build/bin'
    fixture_dir = getattr(args, 'fixture_dir', args.output)
    model = args.models/(bench.PACKED if les else bench.ORIGINAL) if full else fixture_dir/('fold.gguf' if mode == 'plain' else 'fold-les.gguf')
    prompt = args.inputs/(case+'.txt')
    check(sha(prompt) == args.manifest['input'][prompt.name], 'input')
    label = name+'-'+mode
    trace = folder/(label+'.f32')
    cmd = [f'DYLD_LIBRARY_PATH={binary}:{Path.home()}/.local/libomp/lib', 'DYLD_PRINT_LIBRARIES=1',
           'GGML_METAL_SHARED_BUFFERS_ENABLE=1']
    if les:
        cmd.extend(['LLAMA_MOE_F_NOCACHE=1', 'LLAMA_MOE_IO_PRIORITY=1', 'LLAMA_MOE_ADAPT_READ=1',
                    'LLAMA_MOE_RETAIN_REUSE=1', 'LLAMA_MOE_LOG_EVERY_STEP=1'])
    if full and les:
        cmd.append('LLAMA_MOE_LAYER_WINDOWS='+','.join(f'{i}:{w}' for i,w in enumerate(ENTRY['widths'])))
    cmd.extend(map(str, [executable, mode, model, prompt, width, trace]))
    meta = dict(revision=BUILDS[path][1], binary=sha(executable), input_hash=sha(prompt),
                library=sha(binary/'libllama.dylib'), mode=mode, case=case, width=width)
    if full:
        meta['cache'] = bench.prepare_cache(args, folder, label, True, initial)
    else:
        check(digest(model) == fixtures[model.name], 'fixture changed')
    result = bench.measure(folder, label, cmd, initial, meta)
    bench.guard(bench.memory(), initial)
    log = (folder/(label+'.log')).read_text(errors='replace')
    out = (folder/(label+'.out')).read_text().splitlines()
    check(str(binary/'libllama.') in log and str(binary/'libggml-metal.') in log, 'linked libraries')
    check('MTL0 (Apple M5)' in log and not re.search('out of memory|F_NOCACHE .*failed|fallback to shared bank', log, re.I), 'backend')
    if out == ['load=rejected']:
        error = re.search(r'prism\.hadamard weight (?:not found|has no buffer): [^\n]+', log)
        check(not full and error and not trace.exists(), 'unexpected load failure')
        result.update(loaded=False, reason=error[0])
        print(now(), label, 'REJECTED', error[0], flush=True)
    else:
        m = re.fullmatch(r'mode=(\w+) tokens=(\d+) width=(\d+) calls=(\d+) vocab=(\d+)', out[0])
        count = 4124 if case == 'long_4k' else 28
        calls = (count+width-1)//width if mode == 'sync' else 1
        check(m and m[1] == mode and tuple(map(int,m.groups()[1:4])) == (count,width,calls), 'call dimensions')
        vocab = int(m[5])
        check(len(out) == 17 and trace.stat().st_size == 16*vocab*4, 'incomplete trace')
        check(('offloaded 41/41' if full else 'offloaded 5/5') in log, 'offload')
        if not full:
            check(f'loaded {args.fold_count} Hadamard-folded weight(s)' in log, 'missing transformations')
        if les:
            check('bypass (F_NOCACHE=1)' in log and 'pack_layers=' in log, 'LES not active')
        else:
            check('pack_layers=' not in log and 'MoE cache size =' not in log, 'unexpected cache')
        # The older build sends the same line to both stderr and the logger.
        events = re.findall(r'(prefill|decode) #(\d+) tok=(\d+) layers=(\d+)', log)
        rows = [(int(n),int(l)) for _,_,n,l in dict.fromkeys(events)]
        result.update(loaded=True, ids=list(map(int, out[1:])), logits_sha=sha(trace), vocab=vocab, calls=calls,
                      step_rows=rows, tokens=count, width=width)
        if full and les:
            check('40 layers bound decode tensors' in log and 'lookahead-prefetch: on depth=8' in log, 'LES config')
            expected = [min(width,count-i) for i in range(0,count,width)] + [1]*15
            result['widths_verified'] = [n for n,_ in rows] == expected
            result['used'] = [int(n) for n in re.findall(r'pf_used=(\d+)', log)]
        print(now(), label, out[0], 'trace', result['logits_sha'][:12], 'rows', len(rows), flush=True)
    dump(folder/(label+'.json'), result)
    return result


def compare_pair(folder, a, b, records):
    import numpy as np
    if not all(records[x]['loaded'] for x in (a,b)):
        return dict(pair=[a,b], status='not loaded')
    x, y = (np.fromfile(folder/(label+'.f32'), dtype=np.float32).reshape(16,-1) for label in (a,b))
    delta = np.abs(x-y)
    result = dict(pair=[a,b], tokens_equal=records[a]['ids']==records[b]['ids'],
                  bytes_equal=records[a]['logits_sha']==records[b]['logits_sha'], values=x.size,
                  unequal=int(np.count_nonzero(delta)), max_abs_by_step=delta.max(axis=1).tolist())
    print(a,b,'equal tokens',result['tokens_equal'],'different values',result['unequal'],'max',float(delta.max()),flush=True)
    return result


def run(args, order, verify_fold=None):
    for name, path in VERSIONS.items():
        build(args.output, name, path)
    initial = start(args)
    if verify_fold:
        cmd = [sys.executable, '-B', str(HERE/'foldcheck.py'), str(verify_fold)]
        check_result = bench.measure(args.output, 'foldcheck', cmd, initial, dict(fixture=str(verify_fold)))
        dump(args.output/'foldcheck.json', check_result)
        bench.guard(bench.memory(), initial)
        if FEAT in VERSIONS.values():
            path = verify_fold/'fold-les.gguf'
            lib = FEAT/'build/bin'
            cmd = [f'DYLD_LIBRARY_PATH={lib}:{Path.home()}/.local/libomp/lib', 'GGML_METAL_SHARED_BUFFERS_ENABLE=1',
                   str(args.output/'les-ubatch-feat'), 'bindings', str(path), '-', '512', '-']
            check_result = bench.measure(args.output, 'bindings', cmd, initial, dict(fixture=str(path)))
            dump(args.output/'bindings.json', check_result)
    reports = {}
    for i,(case, width, modes) in enumerate(order):
        if i:
            time.sleep(30)
        folded = case in ('fold','first')
        args.fold_count = 1 if case == 'first' else 4
        fixtures = fixture(args,initial,args.fold_count) if folded else None
        if fixtures:
            dump(args.output/'fixtures.json', fixtures)
        for attempt in range(1,4):
            folder = args.output/f'{case}.u{width}.a{attempt}'
            folder.mkdir()
            results = {}
            comparisons = []
            try:
                for name in VERSIONS:
                    for mode in reversed(modes) if name == 'p01' and not folded else modes:
                        if results:
                            time.sleep(30 if case == 'long_4k' else 10)
                        results[name+'-'+mode] = run_one(args, folder, name, mode, 't8' if folded else case,
                                                        width, initial, fixtures)
                    for mode in modes[1:]:
                        comparisons.append(compare_pair(folder,name+'-'+modes[0],name+'-'+mode,results))
                if modes == ['standard']:
                    comparisons.append(compare_pair(folder,'upstream-standard','p01-standard',results))
                for mode in modes:
                    comparisons.append(compare_pair(folder,'feat-'+mode,'p01-'+mode,results))
                dump(folder/'comparisons.json', comparisons)
                reports[case] = comparisons
                break
            except bench.MemoryStop as exc:
                (folder/'pressure').write_text(str(exc)+'\n')
                if attempt == 3:
                    raise
                time.sleep(60)
                initial = start(args)
    dump(args.output/'report.json', reports)
    print(now(), 'COLLECTION COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--cases', nargs='+', choices=('t8','long_4k','fold','first'), default=['t8','long_4k','fold'])
    parser.add_argument('--prepare', type=int, choices=(1,4))
    parser.add_argument('--standard-control', action='store_true', help='run the original 4K GGUF with all expert caches off')
    parser.add_argument('--verify-fold', type=Path, help='independently verify a prior folded fixture before the control')
    opts = parser.parse_args()
    if opts.prepare:
        slice_model(ROOT/'models'/bench.ORIGINAL, opts.output/'fold.gguf', fold_down=opts.prepare)
    elif opts.standard_control:
        VERSIONS['upstream'] = OFFICIAL
        order = [('long_4k', 512, ['standard'])]
        with setup(opts.output, tuple(VERSIONS.values()), order) as options:
            run(options, order, opts.verify_fold)
    else:
        check(not {'first','fold'} <= set(opts.cases), 'use a fresh directory for each folded model')
        order = [(case, 1 if case == 't8' else 512, ['plain','bank','folded'] if case in ('fold','first')
                  else ['sync','single']) for case in opts.cases]
        with setup(opts.output, (FEAT,CANDIDATE), order) as options:
            run(options, order, opts.verify_fold)
