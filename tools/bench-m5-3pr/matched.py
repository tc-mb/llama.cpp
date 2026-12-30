"""Single-budget paired trial of upstream and LES built from the same upstream revision."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import subprocess
import time

import compare
import vision
from compare import ROOT, SUPPORT, OLD, ENTRY, MANIFEST, bench, check, read, sha, now, dump, start
from packed_trio import HASHES
from standard import REFERENCES
from standard_pair import TOKENS

REVS = {'official': '2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5',
        'les': '36cd23759952e3b2aa20ffb1068fcc378d72efb9'}
BUILD = ROOT/'lesprbuild.rOhdMz8k'
DIGESTS = {'official': 'cae2f5a59d20e707827284977e7b2b7d561bb8e0c1175c0686167bc1f79e06e0',
           'les': 'd96599853d07f882c8a0cb3eb0634922988fad0c6c09f8a08ff29191f7b3ae5c'}
SERVERS = {'official': '5924ccd32fa1fa5f4186e6d42c871de792cf167c2b8c212a78b27823dbe793bd',
           'les': '30cce448473a91b10e53a35ac8ef192fc4bac8f7b148dd612c9aee15110110e6'}


def setup(output, schedule):
    args = argparse.Namespace(output=output, build=BUILD, inputs=ROOT/'les-inputs-20261228',
                              models=ROOT/'models', helper=output/'cache-pages', calibrations=0,
                              openmp=True, pair=REVS, revisions=REVS, binaries={})
    args.les_update = args.p0_control = args.buffered = args.coverage = args.trace_4k = False
    args.cache_test = args.les_cache_test = False
    check(Path.cwd() == ROOT/'mc3-bench' and not read('git','status','--porcelain'), 'bench checkout')
    check(read('sysctl','-n','machdep.cpu.brand_string') == 'Apple M5' and
          read('sysctl','-n','hw.memsize') == '34359738368', 'unexpected hardware')
    check('AC Power' in read('pmset','-g','batt') and bench.idle(), 'need AC and idle model host')
    check((BUILD/'exit-code').read_text().strip() == '0', 'build failed')
    for arm, rev in REVS.items():
        d = BUILD/arm
        repo = BUILD/'upstream' if arm == 'official' else ROOT/'les-stable23-1229'
        check(read('git','-C',str(repo),'rev-parse','HEAD') == rev == (d/'revision').read_text().strip(),
              'revision '+arm)
        check(not read('git','-C',str(repo),'status','--porcelain'), 'product checkout')
        check((d/'tree').read_text().strip() == read('git','-C',str(repo),'rev-parse','HEAD^{tree}'), 'tree')
        config = (d/'build/CMakeCache.txt').read_text().splitlines()
        for x in ('CMAKE_BUILD_TYPE:STRING=Release', 'GGML_OPENMP_ENABLED:INTERNAL=ON',
                  'GGML_METAL:BOOL=ON', 'GGML_METAL_EMBED_LIBRARY:BOOL=ON', 'LLAMA_BUILD_MTMD:BOOL=ON',
                  'LLAMA_BUILD_SERVER:BOOL=ON', 'CMAKE_HOME_DIRECTORY:INTERNAL='+str(repo)):
            check(x in config, x)
        check(sha(d/'binaries.sha256') == DIGESTS[arm], 'manifest '+arm)
        sums = {Path(f).name:h for h,f in (line.split() for line in (d/'binaries.sha256').read_text().splitlines())}
        sums['libllama-server-impl.dylib'] = SERVERS[arm]
        check(all(sha(d/'build/bin'/k) == v for k,v in sums.items()), 'binaries '+arm)
        args.binaries[arm] = sums
    check(sha(args.inputs/'manifest.json') == MANIFEST, 'input manifest')
    args.manifest = json.loads((args.inputs/'manifest.json').read_text())
    args.files = bench.file_ids(args)
    for name,digest in HASHES.items():
        check(vision.digest(args.models/name) == digest, 'model checksum '+name)
        print(now(),name,'OK',flush=True)
    args.assets = {f:vision.digest(vision.ASSETS/f) for f in vision.INPUTS}
    args.proj_stamp = (vision.ASSETS/vision.PROJECTOR).stat().st_mtime_ns
    check(args.assets == vision.INPUTS, 'vision files')
    check(not args.helper.exists() and not (output/'metadata.json').exists(), 'fresh directory required')
    subprocess.run(['/usr/bin/cc','-O2','-Wall','-Wextra','-Werror',str(SUPPORT/'cache-pages.c'),
                    '-o',str(args.helper)],env=bench.CLEAN,check=True)
    dump(output/'metadata.json', dict(build=str(BUILD), binaries=args.binaries, revisions=REVS, assets=args.assets,
         harness=read('git','rev-parse','HEAD'), support=OLD, files=args.files, models=HASHES, budget=ENTRY,
         openmp=True, order=schedule, time=now()))
    args.binaries = {arm:{k:sums[k] for k in vision.BINARIES} for arm,sums in args.binaries.items()}
    return args


def run_one(args, folder, case, r, arm, initial):
    args.suite = args.refactor = arm == 'les'
    if case in vision.CASES:
        result = vision.launch(args, folder, case, r, arm, initial)
        check(result['sha'] == REFERENCES[case], 'unexpected visual output')
        check(0 < result['first_output_s'] < result['wall'], 'invalid first output')
    else:
        result = compare.launch(args, folder, case, r, arm, initial)
    record = json.loads((folder/'commands.jsonl').read_text().splitlines()[-1])
    cmd = record['cmd']
    check(record['name'] == arm and record['revision'] == REVS[arm], 'arm')
    check(cmd[cmd.index('-m')+1] == str(args.models/(bench.PACKED if arm=='les' else bench.ORIGINAL)), 'model')
    check((result['tokens'],result['steps']) == (TOKENS[case],127), 'token counts')
    check(int(re.search(r'(\d+)\s+swaps\b', (folder/(arm+'.time')).read_text())[1]) == 0, 'swapped')
    if arm == 'les':
        check(result['published'] >= result['pf_used'] > 0 and result['les_read_mib'] > 0, 'LES activity')
    else:
        check(result['mc_slots'] == 2252 and result['reader'] == 'staged', 'upstream reader')
    return result


def schedule():
    for i,case in enumerate(TOKENS):
        for r in range(5):
            yield case, r, list(REVS)[::(-1 if (i+r)%2 else 1)]


def run(output):
    order = list(schedule())
    args = setup(output, order)
    initial = start(args)
    for i,(case,r,arms) in enumerate(order):
        for attempt in range(1,4):
            folder = output/f'{i:03d}.{case}.r{r}.4096.a{attempt}'
            folder.mkdir()
            print(now(), folder.name, arms, flush=True)
            try:
                a,b = [run_one(args, folder, case, r, arm, initial) for arm in arms]
                check(a['sha'] == b['sha'] and (folder/'les.out').read_bytes() ==
                      (folder/'official.out').read_bytes(), 'output mismatch '+case)
                check(abs(a['mib'] - b['mib']) < 1.02, 'budget')
                (folder/'complete').write_text(now()+'\n')
                break
            except bench.MemoryStop as exc:
                (folder/'pressure').write_text(str(exc)+'\n')
                print(now(), exc, flush=True)
                if attempt == 3:
                    raise
                time.sleep(60)
                initial = start(args)
            except Exception as exc:
                (folder/'error').write_text(str(exc)+'\n')
                raise
    print(now(),'COMPLETE',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    with (BUILD/'active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(parser.parse_args().output)
