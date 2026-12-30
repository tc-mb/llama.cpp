"""Compare standard GGUF LES against the three-PR moe-cache build on M5."""
import argparse
import contextlib
import fcntl
import json
from pathlib import Path
import re
import subprocess
import time

import compare
import vision
from compare import ROOT, SUPPORT, OLD, ENTRY, MANIFEST, bench, check, read, sha, now, dump, start
from standard import REFERENCES

REVISIONS = {'les': '5c4a77dfcf500084038dd8dd17913f25cba865ef', 'combined': compare.REVISIONS['combined']}
BUILDS = {
    'les': ('lesubbuild.QfB4suyK', 'e4f7de3e4d5587561693cad4c2fab5bb03f77dfd714f1f0c6a0dbaf132ae3762'),
    'text': ('mc3ompbuild.JDcuaFaH', '5294fb5b9186458435c47ff6486efd79a3134aa99b5aed86a62a41b3d1ae857a'),
    'vision': ('mc3visbuild.1Req8eIc', '52102b34c906ef0817e15df6851b8652443130542b75b945e8ef3179ce6a510b'),
}
TOKENS = {'t8': 28, 'long_4k': 4124, 'd1': 614, 'd2': 624, 'table': 703}


def schedule():
    arms = ('combined', 'les')
    for i, case in enumerate(TOKENS):
        for r in range(5):
            yield case, r, arms[::-1] if (i+r)%2 else arms


def verify_build(key):
    arm = 'les' if key == 'les' else 'combined'
    repo = ROOT/('les-stable23-1229' if arm == 'les' else 'mc3-combined')
    root = ROOT/BUILDS[key][0]
    d = root/arm
    check(not read('git', '-C', str(repo), 'status', '--porcelain'), 'dirty '+str(repo))
    check(read('git', '-C', str(repo), 'rev-parse', 'HEAD') == REVISIONS[arm] ==
          (d/'revision').read_text().strip(), 'revision '+key)
    check((root/'exit-code').read_text().strip() == '0', 'build failed')
    check(sha(d/'binaries.sha256') == BUILDS[key][1], 'changed build manifest '+key)
    subprocess.run(['/usr/bin/shasum','-a','256','-c','binaries.sha256'],cwd=d,check=True)
    config = (d/'build/CMakeCache.txt').read_text().splitlines()
    for item in ('CMAKE_BUILD_TYPE:STRING=Release','GGML_OPENMP_ENABLED:INTERNAL=ON','GGML_METAL:BOOL=ON',
                 'GGML_METAL_EMBED_LIBRARY:BOOL=ON','CMAKE_HOME_DIRECTORY:INTERNAL='+str(repo),
                 'LLAMA_BUILD_MTMD:BOOL='+('OFF' if key == 'text' else 'ON')):
        check(item in config, 'build '+item)
    return {Path(f).name:h for h,f in (line.split() for line in (d/'binaries.sha256').read_text().splitlines())}


def run_one(args, folder, case, r, arm, initial):
    visual = case in vision.CASES
    les = arm == 'les'
    key = 'les' if les else ('vision' if visual else 'text')
    opts = argparse.Namespace(**vars(args), build=ROOT/BUILDS[key][0], suite=les, refactor=les)
    if visual:
        result = vision.launch(opts, folder, case, r, arm, initial, standard_les=les)
        check(result['sha'] == REFERENCES[case], 'unexpected visual output')
        check(0 < result['first_output_s'] < result['wall'], 'first output')
    else:
        result = compare.launch(opts, folder, case, r, arm, initial, standard_les=les)
    record = json.loads((folder/'commands.jsonl').read_text().splitlines()[-1])
    cmd = record['cmd']
    check(record['name'] == arm and record['revision'] == REVISIONS[arm], 'arm')
    check(cmd[cmd.index('-m')+1] == str(args.models/bench.ORIGINAL), 'model')
    check((result['tokens'],result['steps']) == (TOKENS[case],127), 'token counts')
    check(int(re.search(r'(\d+)\s+swaps\b', (folder/(arm+'.time')).read_text())[1]) == 0, 'process swapped')
    if les:
        check(result['published'] >= result['pf_used'] > 0 and result['les_read_mib'] > 0, 'slot usage')
    else:
        check(result['mc_slots'] == 2252 and result['reader'] == 'direct', 'three-PR reader')
    return result


def run(args):
    initial = start(args)
    for index,(case,r,order) in enumerate(schedule()):
        for attempt in range(1,4):
            folder = args.output/f'{index:03d}.{case}.r{r}.4096.a{attempt}'
            folder.mkdir()
            print(now(), folder.name, order, flush=True)
            try:
                a,b = [run_one(args, folder, case, r, arm, initial) for arm in order]
                check(a['sha'] == b['sha'] and (folder/'les.out').read_bytes() == (folder/'combined.out').read_bytes(),
                      'different output '+case)
                check(abs(a['mib'] - b['mib']) < 1.02, 'budget mismatch')
                (folder/'complete').write_text(now()+'\n')
                break
            except bench.MemoryStop as exc:
                (folder/'pressure').write_text(str(exc)+'\n')
                print(now(), folder.name, exc, flush=True)
                if attempt == 3:
                    raise
                time.sleep(60)
                initial = start(args)
            except Exception as exc:
                (folder/'error').write_text(str(exc)+'\n')
                raise
    print(now(), 'COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    check(Path.cwd() == ROOT/'mc3-bench' and not read('git','status','--porcelain'), 'benchmark checkout')
    check(read('sysctl','-n','machdep.cpu.brand_string') == 'Apple M5' and
          read('sysctl','-n','hw.memsize') == '34359738368', 'unexpected Mac')
    args.inputs = ROOT/'les-inputs-20261228'
    args.models = ROOT/'models'
    args.helper = args.output/'cache-pages'
    args.calibrations = 0
    args.openmp = True
    args.les_update = args.p0_control = args.buffered = args.coverage = args.trace_4k = False
    args.cache_test = args.les_cache_test = False
    args.pair = args.revisions = REVISIONS
    check(sha(args.inputs/'manifest.json') == MANIFEST, 'input manifest')
    args.manifest = json.loads((args.inputs/'manifest.json').read_text())
    with contextlib.ExitStack() as stack:
        for name,_ in BUILDS.values():
            lock = stack.enter_context((ROOT/name/'active.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        sums = {k:verify_build(k) for k in BUILDS}
        args.binaries = {'les':{k:sums['les'][k] for k in vision.BINARIES}}
        args.files = bench.file_ids(args)
        check(args.files[bench.ORIGINAL][2] == 21166255008, 'model size')
        model_hash = vision.digest(args.models/bench.ORIGINAL)
        check(model_hash == '9ecf91e814d7e9adc64325b1b65f8628a9b1bb8da4f61a92869ca7489bfd888e', 'model checksum')
        args.assets = {f:vision.digest(vision.ASSETS/f) for f in vision.INPUTS}
        args.proj_stamp = (vision.ASSETS/vision.PROJECTOR).stat().st_mtime_ns
        check(args.assets == vision.INPUTS, 'vision inputs')
        check(not args.helper.exists() and not (args.output/'metadata.json').exists(), 'fresh directory required')
        subprocess.run(['/usr/bin/cc','-O2','-Wall','-Wextra','-Werror',str(SUPPORT/'cache-pages.c'),
                        '-o',str(args.helper)],env=bench.CLEAN,check=True)
        dump(args.output/'metadata.json', dict(builds=BUILDS, revisions=REVISIONS, model=bench.ORIGINAL, sha=model_hash,
             harness=read('git','rev-parse','HEAD'), support=OLD, files=args.files, assets=args.assets, budget=ENTRY,
             binaries=sums, openmp=True, order=list(schedule()), time=now()))
        run(args)


if __name__ == '__main__':
    main()
