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


def setup(output, schedule, candidate=None):
    feat = getattr(candidate, 'feat_build', None)
    baseline = feat or BUILD
    args = argparse.Namespace(output=output, build=baseline, inputs=ROOT/'les-inputs-20261228',
                              models=ROOT/'models', helper=output/'cache-pages', calibrations=0,
                              openmp=True, pair=REVS, revisions=REVS, binaries={})
    revisions = REVS
    if candidate:
        revisions = {'les': compare.MERGED if feat else REVS['les'], 'les-updated': candidate.revision}
        args.revisions = args.pair = revisions
        args.les_update = candidate.build
        args.vision_builds = {'les': baseline/'les', 'les-updated': candidate.build/'les'}
        # Both builds run at the same verbosity to validate the counters now logged at DEBUG.
        args.verbosity = 5
    else:
        args.les_update = False
    args.feat_pair = bool(feat)
    args.p0_control = args.buffered = args.coverage = args.trace_4k = False
    args.cache_test = args.les_cache_test = False
    check(Path.cwd() == ROOT/'mc3-bench' and not read('git','status','--porcelain'), 'bench checkout')
    check(read('sysctl','-n','machdep.cpu.brand_string') == 'Apple M5' and
          read('sysctl','-n','hw.memsize') == '34359738368', 'unexpected hardware')
    check('AC Power' in read('pmset','-g','batt') and bench.idle(), 'need AC and idle model host')
    check((baseline/'exit-code').read_text().strip() == '0', 'build failed')
    for arm, rev in revisions.items():
        d = args.vision_builds[arm] if candidate else BUILD/arm
        if arm == 'les-updated':
            check((candidate.build/'exit-code').read_text().strip() == '0', 'candidate build failed')
        repo = BUILD/'upstream' if arm == 'official' else ROOT/'les-stable23-1229'
        if feat and arm == 'les':
            repo = d/'src'
            check(read('git','-C',str(repo),'rev-parse','HEAD') == rev, 'feat checkout')
        check((d/'revision').read_text().strip() == rev, 'revision '+arm)
        if candidate and arm == 'les':
            check(read('git','-C',str(repo),'merge-base',rev,candidate.revision) == rev, 'candidate ancestry')
        else:
            check(read('git','-C',str(repo),'rev-parse','HEAD') == rev, 'source '+arm)
        check(not read('git','-C',str(repo),'status','--porcelain'), 'product checkout')
        check((d/'tree').read_text().strip() == read('git','-C',str(repo),'rev-parse',rev+'^{tree}'), 'tree')
        config = (d/'build/CMakeCache.txt').read_text().splitlines()
        for x in ('CMAKE_BUILD_TYPE:STRING=Release', 'GGML_OPENMP_ENABLED:INTERNAL=ON',
                  'GGML_METAL:BOOL=ON', 'GGML_METAL_EMBED_LIBRARY:BOOL=ON', 'LLAMA_BUILD_MTMD:BOOL=ON',
                  'LLAMA_BUILD_SERVER:BOOL=ON', 'CMAKE_HOME_DIRECTORY:INTERNAL='+str(repo)):
            check(x in config, x)
        digest = candidate.digest if arm == 'les-updated' else DIGESTS[arm]
        if feat and arm == 'les':
            digest = candidate.feat_digest
        check(sha(d/'binaries.sha256') == digest, 'manifest '+arm)
        sums = {Path(f).name:h for h,f in (line.split() for line in (d/'binaries.sha256').read_text().splitlines())}
        if arm != 'les-updated' and not feat:
            sums['libllama-server-impl.dylib'] = SERVERS[arm]
        check(set(sums) == set(args.binaries.get('les', sums)), 'binary set '+arm)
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
    dump(output/'metadata.json', dict(build=str(baseline), binaries=args.binaries, revisions=revisions,
         candidate=str(candidate.build) if candidate else None, assets=args.assets,
         harness=read('git','rev-parse','HEAD'), support=OLD, files=args.files, models=HASHES, budget=ENTRY,
         openmp=True, order=schedule, time=now()))
    args.binaries = {arm:{k:sums[k] for k in vision.BINARIES} for arm,sums in args.binaries.items()}
    return args


def run_one(args, folder, case, r, arm, initial):
    args.suite = args.refactor = arm.startswith('les')
    if case in vision.CASES:
        result = vision.launch(args, folder, case, r, arm, initial)
        check(result['sha'] == REFERENCES[case], 'unexpected visual output')
        check(0 < result['first_output_s'] < result['wall'], 'invalid first output')
    else:
        result = compare.launch(args, folder, case, r, arm, initial)
    record = json.loads((folder/'commands.jsonl').read_text().splitlines()[-1])
    cmd = record['cmd']
    check(record['name'] == arm and record['revision'] == args.revisions[arm], 'arm')
    check(cmd[cmd.index('-m')+1] == str(args.models/(bench.PACKED if arm.startswith('les') else bench.ORIGINAL)), 'model')
    check((result['tokens'],result['steps']) == (TOKENS[case],127), 'token counts')
    check(int(re.search(r'(\d+)\s+swaps\b', (folder/(arm+'.time')).read_text())[1]) == 0, 'swapped')
    if arm.startswith('les'):
        if args.les_update:
            log = (folder/(arm+'.log')).read_text(errors='replace')
            marker = '4093.17 MiB planned; 120 projection views' if arm == 'les-updated' else '4093.17 MiB resident; 120 prefill windows'
            check(marker in log, 'unexpected slot layout '+arm)
            if case in vision.CASES and getattr(args, 'feat_pair', False):
                compare.check_window_layout(log, record['revision'])
            check(cmd[cmd.index('-lv')+1] == str(args.verbosity), 'log level')
        check(result['published'] >= result['pf_used'] > 0 and result['les_read_mib'] > 0, 'LES activity')
    else:
        check(result['mc_slots'] == 2252 and result['reader'] == 'staged', 'upstream reader')
    return result


def schedule(arms, cases, rounds=4):
    for i,case in enumerate(cases):
        for r in range(rounds + 1):
            yield case, r, list(arms)[::(-1 if (i+r)%2 else 1)]


def run(output, candidate):
    labels = vision.PAIR if candidate else list(REVS)
    cases = candidate.cases if candidate else TOKENS
    order = list(schedule(labels, cases, candidate.rounds if candidate else 4))
    args = setup(output, order, candidate)
    initial = start(args)
    for i,(case,r,arms) in enumerate(order):
        if candidate and i:
            delay = 90 if r == 0 else (30 if case == 'long_4k' else 10)
            print(now(), 'cooling', delay, flush=True)
            time.sleep(delay)
        for attempt in range(1,4):
            folder = output/f'{i:03d}.{case}.r{r}.4096.a{attempt}'
            folder.mkdir()
            print(now(), folder.name, arms, flush=True)
            try:
                a = run_one(args, folder, case, r, arms[0], initial)
                if candidate:
                    time.sleep(30 if case == 'long_4k' else 10)
                b = run_one(args, folder, case, r, arms[1], initial)
                check(a['sha'] == b['sha'] and (folder/(arms[0]+'.out')).read_bytes() ==
                      (folder/(arms[1]+'.out')).read_bytes(), 'output mismatch '+case)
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
    parser.add_argument('--build', type=Path)
    parser.add_argument('--revision')
    parser.add_argument('--digest')
    parser.add_argument('--cases', nargs='+', choices=list(TOKENS), default=list(TOKENS))
    parser.add_argument('--rounds', type=int, choices=(2,4), default=4)
    parser.add_argument('--feat-build', type=Path, help='Independent build with detached feat/support-les checkout in les/src')
    parser.add_argument('--feat-digest')
    opts = parser.parse_args()
    if opts.feat_build or opts.feat_digest:
        check(opts.build and opts.feat_digest and opts.feat_build and opts.feat_build.is_absolute(),
              'feat comparison requires both builds and both digests')
    if opts.build:
        check(opts.revision and opts.digest and opts.build.is_absolute(), 'missing candidate build details')
    with ((opts.feat_build or BUILD)/'active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(opts.output, opts if opts.build else None)
