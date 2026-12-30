"""Four counterbalanced trials of standard cache, packed cache and LES P0.1 per prompt."""
import argparse
from contextlib import ExitStack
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
from standard_pair import TOKENS, BUILDS, verify_build

P01 = '6e28149a426f845644892c7bc49e816511fefa3c'
P01_BUILDS = {
    'les': ('lesucbuild.4tAkjz7W', 'e9890e9762a104172016bf569c446a707c17ac201f9370e8c4800baefacb82e2'),
    'les-updated': ('lesucvisbuild.cceX2S6z', '6201c6e83f1c05f75151dd486e53c9656cf389fb86e7bc0aab05e2338c24978a'),
}
HASHES = {bench.ORIGINAL: '9ecf91e814d7e9adc64325b1b65f8628a9b1bb8da4f61a92869ca7489bfd888e',
          bench.PACKED: '6eccf1164f72df2f0cc57fc5e794d5c459baeecac7dd6cbcda12637800d65598'}


def schedule():
    for i,case in enumerate(TOKENS):
        arms = ['combined','packed','les-updated' if case in vision.CASES else 'les']
        arms = arms[i%3:]+arms[:i%3]
        for r,order in enumerate(((0,2,1),(0,1,2),(2,1,0),(1,2,0),(0,2,1))):
            yield case,r,[arms[k] for k in order]


def verify(args):
    repo = ROOT/'les-stable23-1229'
    check(Path.cwd() == ROOT/'mc3-bench' and not read('git','status','--porcelain'), 'benchmark checkout')
    check(read('git','-C',str(repo),'rev-parse','HEAD') == args.revision and
          not read('git','-C',str(repo),'status','--porcelain'), 'product checkout')
    check(read('sysctl','-n','machdep.cpu.brand_string') == 'Apple M5' and
          read('sysctl','-n','hw.memsize') == '34359738368', 'unexpected Mac')
    sums = {k:verify_build(k) for k in ('text','vision')}
    for arm in ('les','les-updated','packed'):
        d = args.roots[arm]/arm
        check((d.parent/'exit-code').read_text().strip() == '0', 'build failed')
        check((d/'revision').read_text().strip() == args.revisions[arm], 'revision '+arm)
        if arm == 'packed':
            check((d/'tree').read_text().strip() == args.tree, 'packed tree')
            check((d/'baseline').read_text().strip() == compare.REVISIONS['combined'], 'base')
            check(sha(d/'binaries.sha256') == args.digest, 'packed build manifest')
        else:
            check(sha(d/'binaries.sha256') == P01_BUILDS[arm][1], 'P0.1 build manifest')
        subprocess.run(['/usr/bin/shasum','-a','256','-c','binaries.sha256'], cwd=d,check=True)
        config = (d/'build/CMakeCache.txt').read_text().splitlines()
        for item in ('CMAKE_BUILD_TYPE:STRING=Release','GGML_OPENMP_ENABLED:INTERNAL=ON','GGML_METAL:BOOL=ON',
                     'GGML_METAL_EMBED_LIBRARY:BOOL=ON','LLAMA_BUILD_MTMD:BOOL='+('OFF' if arm=='les' else 'ON')):
            check(item in config, 'build '+item)
        sums[arm] = {Path(f).name:h for h,f in (line.split() for line in (d/'binaries.sha256').read_text().splitlines())}
    args.binaries = sums
    check(sha(args.inputs/'manifest.json') == MANIFEST, 'input manifest')
    args.manifest = json.loads((args.inputs/'manifest.json').read_text())
    args.files = bench.file_ids(args)
    for name,digest in HASHES.items():
        check(vision.digest(args.models/name) == digest, 'model checksum '+name)
        print(now(),name,'OK',flush=True)
    args.assets = {f:vision.digest(vision.ASSETS/f) for f in vision.INPUTS}
    args.proj_stamp = (vision.ASSETS/vision.PROJECTOR).stat().st_mtime_ns
    check(args.assets == vision.INPUTS, 'vision inputs')


def launch(args, folder, case, r, arm, initial):
    visual = case in vision.CASES
    les = arm.startswith('les')
    key = ('vision' if visual else 'text') if arm == 'combined' else arm
    opts = argparse.Namespace(**vars(args), build=args.roots[key], suite=les, refactor=les)
    if visual:
        result = vision.launch(opts,folder,case,r,arm,initial)
        check(result['sha'] == REFERENCES[case], 'unexpected visual output')
        check(0 < result['first_output_s'] < result['wall'], 'first output')
    else:
        result = compare.launch(opts,folder,case,r,arm,initial)
    record = json.loads((folder/'commands.jsonl').read_text().splitlines()[-1])
    cmd = record['cmd']
    check(record['name'] == arm and record['revision'] == args.revisions[arm], 'arm')
    check(cmd[cmd.index('-m')+1] == str(args.models/(bench.ORIGINAL if arm=='combined' else bench.PACKED)), 'model')
    check((result['tokens'],result['steps']) == (TOKENS[case],127), 'token counts')
    check(int(re.search(r'(\d+)\s+swaps\b', (folder/(arm+'.time')).read_text())[1]) == 0, 'process swapped')
    log = (folder/(arm+'.log')).read_text(errors='replace')
    if les:
        check(result['published'] >= result['pf_used'] > 0 and result['les_read_mib'] > 0, 'slot usage')
    else:
        check(result['mc_slots'] == 2252 and result['reader'] == 'direct', 'three-PR reader')
        check('--moe-slot-bank' not in cmd and 'lookahead-prefetch:' not in log, 'LES active')
        marker = re.search(r'packed preadv warm=(\d+) fills=(\d+) large_projection_ranges=(\d+)',log)
        if arm == 'packed':
            check('packed MoE source: 40 layers, 120 projections' in log and marker is not None, 'packed path')
            warm,fills,ranges = map(int,marker.groups())
            check(warm==2252 and fills>0 and (case=='t8' or ranges>0), 'packed counters')
            print(now(),folder.name,marker[0],flush=True)
        else:
            check(not marker and 'packed MoE source:' not in log, 'unexpected packed source')
    return result


def run(args):
    args.calibrations = 0
    initial = start(args)
    for index,(case,r,order) in enumerate(schedule()):
        for attempt in range(1,4):
            folder = args.output/f'{index:03d}.{case}.r{r}.4096.a{attempt}'
            folder.mkdir()
            print(now(),folder.name,order,flush=True)
            try:
                results = {a:launch(args,folder,case,r,a,initial) for a in order}
                check(len({(folder/(a+'.out')).read_bytes() for a in order})==1, 'different output '+case)
                for k in ('mc_slots','mc_hits','mc_misses'):
                    check(results['packed'][k] == results['combined'][k], 'routing changed '+k)
                (folder/'complete').write_text(now()+'\n')
                break
            except bench.MemoryStop as exc:
                (folder/'pressure').write_text(str(exc)+'\n')
                print(now(),folder.name,exc,flush=True)
                if attempt == 3:
                    raise
                time.sleep(60)
                initial = start(args)
            except Exception as exc:
                (folder/'error').write_text(str(exc)+'\n')
                raise
    print(now(),'COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('packed',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('revision')
    parser.add_argument('tree')
    parser.add_argument('digest')
    args=parser.parse_args()
    args.inputs=ROOT/'les-inputs-20261228'
    args.models=ROOT/'models'
    args.helper=args.output/'cache-pages'
    args.openmp=True
    args.les_update=args.p0_control=args.buffered=args.coverage=args.trace_4k=False
    args.cache_test=args.les_cache_test=False
    args.pair=args.revisions={'les':P01,'les-updated':P01,'combined':compare.REVISIONS['combined'],'packed':args.revision}
    args.roots={k:ROOT/v[0] for k,v in {**BUILDS,**P01_BUILDS}.items()}
    args.roots['packed']=args.packed
    with ExitStack() as stack:
        for root in args.roots.values():
            lock=stack.enter_context((root/'active.lock').open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify(args)
        check(not args.helper.exists() and not (args.output/'metadata.json').exists(), 'fresh directory required')
        subprocess.run(['/usr/bin/cc','-O2','-Wall','-Wextra','-Werror',str(SUPPORT/'cache-pages.c'),
                        '-o',str(args.helper)],env=bench.CLEAN,check=True)
        dump(args.output/'metadata.json',dict(builds={k:str(v) for k,v in args.roots.items()},
             revisions=args.revisions, tree=args.tree, hashes=HASHES, harness=read('git','rev-parse','HEAD'),
             support=OLD,files=args.files,assets=args.assets,budget=ENTRY,binaries=args.binaries,
             openmp=True,order=list(schedule()),time=now()))
        run(args)


if __name__=='__main__':
    main()
