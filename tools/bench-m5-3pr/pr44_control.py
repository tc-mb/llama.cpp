"""Compare unmodified V4.7 settings across builds and isolate Qwen4's file-cache policy."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import re
import subprocess
import threading
import time

import compare
import qwen4
from compare import ROOT, SUPPORT, MANIFEST, bench, check, dump, now, read, sha, start
from packed_trio import HASHES
from plain import digest
from diagnose_4k import sample_thermal

FEAT = 'add425b7f6d085bc9ef4c7a37809e8387636b0e5'
CANDIDATE = '886cca23c23a099074ba3b1d699bd477bfead1ae'
QWEN_HASH = '0256d5dfe4b2d1682bdf5aa4832d0e90a3a719a6d5b5a39b30ca2389347fe189'


def setup(args):
    check(Path.cwd() == ROOT/'mc3-bench' and not read('git','status','--porcelain'), 'runner')
    check(qwen4.validate(args.candidate) == CANDIDATE, 'candidate')
    for build, repo, rev, manifest in [
        (args.candidate, args.candidate/'src', CANDIDATE, '8417a7659724262b9a5dc5a66140f0842563dfddc308ec01e15944ed587766ae'),
        (args.feat, ROOT/'les-stable23-1229', FEAT, '2614488dfb7b381257be1c36d0e852d872752ee49701d5fe444d3391982c57d2'),
    ]:
        check(read('git','-C',str(repo),'rev-parse','HEAD') == rev and not read('git','-C',str(repo),'status','--porcelain'), 'checkout')
        check((build/'revision').read_text().strip() == rev and (build/'build.rc').read_text().strip() == '0', 'build')
        check((build/'tree').read_text().strip() == read('git','-C',str(repo),'rev-parse','HEAD^{tree}'), 'tree')
        check(sha(build/'binaries.sha256') == manifest, 'manifest')
        subprocess.run(['shasum','-a','256','-c','binaries.sha256'], cwd=build, check=True)
        cache = (build/'build/CMakeCache.txt').read_text().splitlines()
        for line in ('CMAKE_BUILD_TYPE:STRING=Release','GGML_METAL:BOOL=ON','GGML_METAL_EMBED_LIBRARY:BOOL=ON',
                     'GGML_OPENMP_ENABLED:INTERNAL=ON','CMAKE_HOME_DIRECTORY:INTERNAL='+str(repo)):
            check(line in cache, line)
    args.inputs = ROOT/'les-inputs-20261228'
    args.models = ROOT/'models'
    check(sha(args.inputs/'manifest.json') == MANIFEST, 'inputs')
    args.manifest = json.loads((args.inputs/'manifest.json').read_text())
    args.files = bench.file_ids(args)
    args.helper = args.output/'cache-pages'
    args.calibrations = 0
    args.pair = {'les':FEAT, 'les-updated':CANDIDATE}
    args.suite = args.openmp = True
    args.verbosity = 5
    args.build = args.feat
    args.les_update = args.candidate
    args.coverage = args.p0_control = args.cache_test = args.les_cache_test = False
    subprocess.run(['cc','-O2','-Wall','-Werror',str(SUPPORT/'cache-pages.c'),'-o',str(args.helper)],check=True)
    if {'t8','long_4k'}.intersection(args.cases):
        check(digest(args.models/bench.PACKED) == HASHES[bench.PACKED], 'V4.7 model')
    dump(args.output/'metadata.json', dict(runner=read('git','rev-parse','HEAD'), feat=FEAT, candidate=CANDIDATE,
                                         files=args.files, schedule=args.cases, trace=args.trace_4k, reverse=args.reverse, position_check=args.position_check, time=now()))


def pages(helper, mode, files):
    items = {}
    for i in range(0, len(files), 2):
        paths = [files[i], files[min(i+1,len(files)-1)]]
        data = read(str(helper), mode, *map(str,paths))
        if mode == 'inspect':
            results = [json.loads(line) for line in data.splitlines()]
            check(len(results) == 2, 'page inspection')
            for p, entry in zip(paths,results):
                check(entry['pages'] == (p.stat().st_size+16383)//16384, 'page count')
                items[p.name] = entry
    return items


def qwen_run(args, folder, arm, state, initial):
    mode = 'mmap' if arm in ('feat','pr44') else arm
    build = args.feat if arm == 'feat' else args.candidate
    cmd = qwen4.command(args.candidate, 2, mode)
    if mode == 'mmap':
        cmd = [s.replace(str(args.candidate/'build/bin'), str(build/'build/bin')) for s in cmd]
        files = sorted(qwen4.FIRST.parent.glob('*.gguf'))
        check(len(files)==3, 'Qwen4 shards')
    else:
        files = [Path(cmd[cmd.index('-m')+1])]
        cmd.insert(0,'LLAMA_MOE_LOG_EVERY_STEP=1')
    check(bench.idle(), 'competing model')
    if state == 'cold':
        for _ in range(3):
            pages(args.helper,'evict',files)
            pre = pages(args.helper,'inspect',files)
            if bench.empty(pre):
                break
            time.sleep(0.5)
        check(bench.empty(pre), 'residual pages')
    else:
        pre = pages(args.helper,'inspect',files)
        check(not bench.empty(pre), 'no warmed pages')
    meta = dict(arm=arm, state=state, pre=pre, revision=FEAT if arm=='feat' else CANDIDATE)
    result = bench.measure(folder, mode, cmd, initial, meta)
    check(result['sha'] == QWEN_HASH, 'different Qwen4 output')
    result.update(qwen4.metrics(folder, 2, mode))
    result.update(meta, post=pages(args.helper,'inspect',files))
    log = (folder/(mode+'.log')).read_text()
    check('F_NOCACHE set failed' not in log,'I/O setting')
    if mode != 'mmap':
        rows = re.findall(r'\[les\] decode #(\d+) tok=1 layers=40 .*?miss=(\d+).*?pread_wall=([\d.]+)ms.*?bytes=([\d.]+)MiB',log)
        check([int(t[0]) for t in rows] == list(range(1,128)), 'step trace')
        result.update(misses=sum(int(t[1]) for t in rows), sync_ms=sum(float(t[2]) for t in rows),
                      sync_mib=sum(float(t[3]) for t in rows))
    dump(folder/'result.json', result)
    print(now(), arm, state, result['pp'],result['tg'],round(result['ssd_mib']),round(result.get('sync_ms',0)),flush=True)


def blocks(case, rounds):
    if case == 'policy':
        # Each hot start immediately follows an identical auto cold run. Reverse the blocks on pass 2.
        for order in ('auto','direct'), ('direct','auto'):
            yield [('auto','cold'),(order[0],'warm'),('direct','cold'),('auto','cold'),(order[1],'warm')]
    else:
        for r in range(rounds+1):
            order = ('feat','pr44') if r%2==0 else ('pr44','feat')
            yield [(arm,'cold') for arm in order]


def main(args):
    setup(args)
    initial = start(args)
    last = None
    for case in args.cases:
        order = blocks(case, args.rounds)
        if args.position_check:
            # The previous slowdowns were at starts 3 and 4. Put the same baseline in both positions.
            order = [[(arm,'cold')]*2 for arm in ('pr44','feat')]
        for r, block in enumerate(order):
            if args.reverse:
                block = block[::-1]
            for attempt in range(1,4):
                dest = args.output/f'{case}.r{r}.a{attempt}'
                dest.mkdir()
                try:
                    for pos,(arm,state) in enumerate(block):
                        if last is not None:
                            time.sleep(90 if last != case else 30 if case=='long_4k' else 10)
                        last = case
                        folder = dest/f'{pos}.{arm}.{state}'
                        folder.mkdir()
                        print(now(), dest.name,folder.name,flush=True)
                        if case in ('t8','long_4k'):
                            build = args.feat if arm == 'feat' else args.candidate
                            label = 'les' if arm=='feat' else 'les-updated'
                            compare.launch(args,folder,case,r,label,initial,bin_dir=build/'build/bin')
                        else:
                            qwen_run(args,folder,arm,state,initial)
                        bench.guard(bench.memory(),initial)
                    outputs = [x.read_bytes() for x in dest.glob('*/*.out')]
                    check(len(outputs)==len(block) and outputs[0] and len(set(outputs))==1,'output mismatch')
                    (dest/'complete').write_text(now()+'\n')
                    break
                except bench.MemoryStop as e:
                    (dest/'pressure').write_text(str(e)+'\n')
                    print(now(), 'stopped', str(e), flush=True)
                    if attempt==3:
                        raise
                    time.sleep(60)
                    initial=start(args)
    print(now(),'COMPLETE',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('feat',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--cases',nargs='+',choices=('t8','long_4k','mmap','policy'),required=True)
    parser.add_argument('--rounds',type=int,default=2)
    parser.add_argument('--trace-4k', action='store_true')
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--position-check', action='store_true')
    opts = parser.parse_args()
    if opts.position_check:
        check(opts.trace_4k and not opts.reverse, 'position check needs 4K tracing')
    if opts.trace_4k or opts.reverse:
        check(opts.cases == ['long_4k'], 'tracing and reversed order are for 4K comparisons')
    if opts.trace_4k:
        stop = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            states = pool.submit(sample_thermal, stop)
            try:
                main(opts)
            finally:
                stop.set()
                dump(opts.output/'thermal.json', states.result())
    else:
        main(opts)
