"""Check ordinary and official-cache inference on the same full standard GGUF."""
import argparse
import contextlib
import fcntl
import json
from pathlib import Path
import re
import subprocess
import time

import compare
import matched
from compare import ROOT, MANIFEST, SUPPORT, OLD, bench, check, dump, now, read, sha, start
from packed_trio import HASHES
from plain import digest as model_digest

OFFICIAL = matched.BUILD/'official'
CANDIDATE = ROOT/'lesreviewbuild.5IyJU745/les'
FEAT = ROOT/'lesfeatbuild.1qJLZUWh/les'
BUILDS = {
    OFFICIAL: (matched.BUILD/'upstream', matched.REVS['official'], matched.DIGESTS['official']),
    CANDIDATE: (ROOT/'les-stable23-1229', '04a610901515e6c2482195c14e0edd81633ab557',
                '4f3965f7fa6d1def8d49a886adb149e41bacc8e395cf4839608ac1a19c2ccada'),
    FEAT: (FEAT/'src', compare.MERGED, '9db88ed4575e5291e11f291f07be9dab0b4ae945b5e82cdda63f68eb88bb6c05'),
}


@contextlib.contextmanager
def setup(output, paths, order):
    check(Path.cwd() == ROOT/'mc3-bench' and not read('git', 'status', '--porcelain'), 'benchmark checkout')
    check(output.is_absolute() and output.resolve().parent == ROOT and not (output/'metadata.json').exists(), 'output')
    check(read('sysctl', '-n', 'machdep.cpu.brand_string') == 'Apple M5' and
          read('sysctl', '-n', 'hw.memsize') == '34359738368' and 'AC Power' in read('pmset', '-g', 'batt'), 'host')
    args = argparse.Namespace(output=output, build=matched.BUILD, inputs=ROOT/'les-inputs-20261228',
                              models=ROOT/'models', helper=output/'cache-pages', calibrations=0,
                              openmp=True, buffered=False, coverage=False, trace_4k=False,
                              p0_control=False, cache_test=False, les_cache_test=False)
    builds = {}
    with contextlib.ExitStack() as locks:
        for path in paths:
            lock = locks.enter_context((path.parent/'active.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            repo, revision, checksum = BUILDS[path]
            head = read('git','-C',str(repo),'rev-parse','HEAD')
            if path == CANDIDATE and head != revision:
                # The archived pre-fix build and its direct successor share the source directory.
                check(any(BUILDS[p][:2] == (repo, head) for p in paths) and
                      read('git','-C',str(repo),'rev-parse','HEAD^') == revision, 'archive parent')
            else:
                check(head == revision, 'source revision')
            check(not read('git','-C',str(repo),'status','--porcelain') and
                  (path/'revision').read_text().strip() == revision and
                  read('git','-C',str(repo),'rev-parse',revision+'^{tree}') == (path/'tree').read_text().strip(), 'checkout')
            check((path.parent/'exit-code').read_text().strip() == '0' and
                  sha(path/'binaries.sha256') == checksum, 'build')
            subprocess.run(['/usr/bin/shasum', '-a', '256', '-c', 'binaries.sha256'], cwd=path, check=True)
            config = (path/'build/CMakeCache.txt').read_text().splitlines()
            for item in ('CMAKE_BUILD_TYPE:STRING=Release', 'CMAKE_HOME_DIRECTORY:INTERNAL='+str(repo),
                         'GGML_OPENMP_ENABLED:INTERNAL=ON', 'GGML_METAL:BOOL=ON', 'GGML_METAL_EMBED_LIBRARY:BOOL=ON'):
                check(item in config, item)
            builds[str(path)] = dict(revision=revision, manifest=checksum)
        check(sha(args.inputs/'manifest.json') == MANIFEST, 'manifest')
        args.manifest = json.loads((args.inputs/'manifest.json').read_text())
        args.files = bench.file_ids(args)
        check(bench.idle() and bench.memory()['pressure'] == 1, 'need idle machine')
        for name, digest in HASHES.items():
            check(model_digest(args.models/name) == digest, 'model '+name)
            print(now(), name, 'OK', flush=True)
        subprocess.run(['/usr/bin/cc', '-O2', '-Wall', '-Werror', str(SUPPORT/'cache-pages.c'),
                        '-o', str(args.helper)], check=True)
        dump(output/'metadata.json', dict(builds=builds, harness=read('git','rev-parse','HEAD'), support=OLD,
             files=args.files, models=HASHES, order=order, time=now()))
        yield args


def run(args, order):
    initial = start(args)
    for index, (mode, case, r, labels) in enumerate(order):
        if index:
            time.sleep(90 if r == 0 else 30 if case == 'long_4k' else 10)
        args.pair = {mode: BUILDS[OFFICIAL][1], mode+'-updated': BUILDS[CANDIDATE][1]}
        args.suite = mode == 'official'
        for attempt in range(1, 4):
            folder = args.output/f'{index:03}.{mode}.{case}.r{r}.a{attempt}'
            folder.mkdir()
            print(now(), folder.name, labels, flush=True)
            try:
                for i, label in enumerate(labels):
                    if i:
                        time.sleep(30 if case == 'long_4k' else 10)
                    args.les_update = CANDIDATE.parent if label.endswith('-updated') else None
                    result = compare.launch(args, folder, case, r, label, initial)
                    cmd = json.loads((folder/'commands.jsonl').read_text().splitlines()[-1])['cmd']
                    check(cmd[cmd.index('-m')+1] == str(args.models/bench.ORIGINAL) and '--moe-slot-bank' not in cmd
                          and ('--moe-cache-mib' in cmd) == args.suite, 'model or mode')
                    check(re.search(r'\b0\s+swaps\b', (folder/(label+'.time')).read_text()), 'swapped')
                    if args.suite:
                        check(result['mc_slots'] == 2252 and result['reader'] == 'staged', 'cache path')
                check((folder/(labels[0]+'.out')).read_bytes() == (folder/(labels[1]+'.out')).read_bytes(), 'outputs')
                (folder/'complete').write_text(now()+'\n')
                break
            except bench.MemoryStop as exc:
                (folder/'pressure').write_text(str(exc)+'\n')
                if attempt == 3:
                    raise
                time.sleep(60)
                initial = start(args)
    print(now(), 'COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--modes', nargs='+', choices=('official','plain'), default=['official','plain'])
    parser.add_argument('--cases', nargs='+', choices=('t8','long_4k'), default=['t8'])
    parser.add_argument('--reverse', action='store_true', help='swap launch order within every pair, including warmup')
    opts = parser.parse_args()
    order = [(mode, *row) for mode in opts.modes
             for row in matched.schedule((mode, mode+'-updated'), opts.cases, 2)]
    if opts.reverse:
        order = [(mode, case, r, labels[::-1]) for mode,case,r,labels in order]
    with setup(opts.output, (OFFICIAL, CANDIDATE), order) as options:
        run(options, order)
