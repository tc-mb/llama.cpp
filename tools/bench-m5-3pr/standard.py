"""Validate LES on the original GGUF, without using a packed model for inference."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

import compare
import vision
from compare import ROOT, SUPPORT, OLD, ENTRY, MANIFEST, bench, check, read, sha, now, dump, start

REFERENCES = {
    'd1': 'b2339fe7adc5aab0a80e8467e348c62e5ab8d51440ea3944100ec9e26e5576e9',
    'd2': '4f6bdc4cdfb2598d7e7f7daf22d929c3c76bda28ed756beb39ce24754214cddc',
    'table': '619f6593a61424e3dc39ef662ab7b47c661a168f4360c9312fffb7d9c13e601e',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('build', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('revision')
    args = parser.parse_args()
    args.inputs = ROOT/'les-inputs-20261228'
    args.models = ROOT/'models'
    args.helper = args.output/'cache-pages'
    args.calibrations = 0
    args.openmp = args.suite = True
    args.p0_control = args.buffered = args.coverage = args.trace_4k = args.cache_test = args.les_cache_test = False
    args.les_update = args.build
    args.refactor = args.revision
    args.pair = args.revisions = {'les': args.revision, 'official': args.revision}
    repo = ROOT/'les-stable23-1229'
    d = args.build/'les'
    check(Path.cwd() == ROOT/'mc3-bench' and not read('git','status','--porcelain'), 'benchmark checkout')
    check(read('sysctl','-n','machdep.cpu.brand_string') == 'Apple M5', 'wrong CPU')
    check(read('sysctl','-n','hw.memsize') == '34359738368', 'wrong memory')
    check(not read('git','-C',str(repo),'status','--porcelain'), 'product checkout')
    check((args.build/'exit-code').read_text().strip() == '0', 'build failed')
    check(args.revision == read('git','-C',str(repo),'rev-parse','HEAD') == (d/'revision').read_text().strip(), 'revision')
    check((d/'tree').read_text().strip()==read('git','-C',str(repo),'rev-parse','HEAD^{tree}'), 'tree')
    check((d/'original.sha256').read_text().split()[0]=='9ecf91e814d7e9adc64325b1b65f8628a9b1bb8da4f61a92869ca7489bfd888e', 'model checksum')
    config = (d/'build/CMakeCache.txt').read_text().splitlines()
    for item in ['CMAKE_BUILD_TYPE:STRING=Release','GGML_OPENMP_ENABLED:INTERNAL=ON','GGML_METAL:BOOL=ON',
                 'GGML_METAL_EMBED_LIBRARY:BOOL=ON','LLAMA_BUILD_MTMD:BOOL=ON','CMAKE_HOME_DIRECTORY:INTERNAL='+str(repo)]:
        check(item in config, 'build '+item)
    sums = {Path(f).name:h for h,f in [x.split() for x in (d/'binaries.sha256').read_text().splitlines()]}
    check(all(sha(d/'build/bin'/f)==value for f,value in sums.items()), 'binaries')
    args.binaries = {'les': {k:sums[k] for k in vision.BINARIES}}
    check(sha(args.inputs/'manifest.json')==MANIFEST, 'input manifest')
    args.manifest = json.loads((args.inputs/'manifest.json').read_text())
    args.assets = {f:vision.digest(vision.ASSETS/f) for f in vision.INPUTS}
    args.proj_stamp = (vision.ASSETS/vision.PROJECTOR).stat().st_mtime_ns
    check(args.assets==vision.INPUTS,'vision inputs')
    # Use the existing two-file page residency check. Only ORIGINAL is passed to the model loaders.
    args.files = bench.file_ids(args)
    check(args.files[bench.ORIGINAL][2]==21166255008,'model size')
    check(not args.helper.exists() and not (args.output/'metadata.json').exists(), 'fresh directory required')
    with (args.build/'active.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run(['/usr/bin/cc','-O2','-Wall','-Wextra','-Werror',str(SUPPORT/'cache-pages.c'),
                        '-o',str(args.helper)],env=bench.CLEAN,check=True)
        dump(args.output/'metadata.json',dict(build=str(args.build), model=bench.ORIGINAL, revision=args.revision,
             harness=read('git','rev-parse','HEAD'), support=OLD, files=args.files, assets=args.assets,
             budget=ENTRY, binaries=sums, openmp=True, time=now()))
        initial = start(args)
        cases = ('t8', 'long_4k', *vision.CASES)
        tasks = [(case, 'les', r) for case in cases for r in range(3)] + [('t8','official',0)]
        for index,(case,arm,r) in enumerate(tasks):
            for attempt in range(1,4):
                folder=args.output/f'{index:03d}.{case}.r{r}.4096.a{attempt}'
                folder.mkdir()
                try:
                    if case in vision.CASES:
                        result = vision.launch(args,folder,case,r,arm,initial,standard_les=True)
                        check(result['sha']==REFERENCES[case], 'different visual output '+case)
                    else:
                        result = compare.launch(args,folder,case,r,arm,initial,standard_les=True)
                    cmd=json.loads((folder/'commands.jsonl').read_text())['cmd']
                    check(cmd[cmd.index('-m')+1] == str(args.models/bench.ORIGINAL),'unexpected model')
                    if arm=='les':
                        check(result['published']>=result['pf_used']>0 and result['les_read_mib']>0, 'slot consumption')
                    (folder/'complete').write_text(now()+'\n')
                    break
                except bench.MemoryStop as exc:
                    (folder/'pressure').write_text(str(exc)+'\n')
                    if attempt==3:
                        raise
                    time.sleep(60)
                    initial=start(args)
                except Exception as exc:
                    (folder/'error').write_text(str(exc)+'\n')
                    raise
        print(now(),'COMPLETE',flush=True)


if __name__=='__main__':
    main()
