"""Retest the saved folded fixtures, full model logits, and non-LES paths on M5."""
import argparse
import json
from pathlib import Path
import re
import time

import compare
import ubatch
from compare import ROOT, bench, check, dump, now, start
from regression import BUILDS, CANDIDATE, OFFICIAL, setup

REVISION = 'add425b7f6d085bc9ef4c7a37809e8387636b0e5'
FIRST = ROOT/'lesfold.u2cvRFnf'
FOUR = ROOT/'leschecks.NM8h9Y4J'
REFERENCES = {
    'first': (FIRST, 'f88f23130da07f7fb0469bcd0d2adb50d18b40a213e01a3a3871716855c3c903'),
    'fold': (FOUR, '608c92efc919da3120debfd934ac074c7858186e6cda45341a1124c6920c80b7'),
    't8': (FOUR, '84508a45f4b5e366b6492019fdc939f588eba63124da2846ae7e7b30fe0f0500'),
    'long_4k': (FOUR, '8a7c21b6e6147bc39d11fe5ecb6dcb7f85b766c13af63a8e6ef8ab6d328ab912'),
}


def verify(args, folder, case, initial):
    root, ref_hash = REFERENCES[case]
    full = case in ('t8','long_4k')
    width = 1 if case == 't8' else 512
    modes = ['single'] if full else ['plain','bank','folded']
    ref = root/f'{case}.u{width}.a1'/('p01-single' if full else 'p01-plain')
    reference = json.loads(ref.with_suffix('.json').read_text())
    check(reference['logits_sha'] == ref_hash and compare.sha(ref.with_suffix('.f32')) == ref_hash, 'baseline')
    args.fixture_dir = root
    args.fold_count = 1 if case == 'first' else 4
    fixtures = None if full else json.loads((root/'fixtures.json').read_text())
    dump(folder/'reference.json', dict(path=str(ref), trace=ref_hash, fixtures=fixtures))
    records = {}
    for i, mode in enumerate(modes):
        if i:
            time.sleep(10)
        label = 'p01-'+mode
        records[label] = result = ubatch.run_one(args, folder, 'p01', mode, case if full else 't8', width, initial, fixtures)
        if result['loaded']:
            log = (folder/(label+'.log')).read_text(errors='replace')
            if full:
                check(result['widths_verified'] and any(result['used']), 'subdivision and prefetch')
            elif mode == 'bank':
                check('decode-cache: off' in log, 'bank only')
            elif mode == 'folded':
                check('decode-cache: on cache=12' in log, 'window')
    if not full:
        dump(folder/'comparisons.json', [ubatch.compare_pair(folder,'p01-plain','p01-'+m,records) for m in modes[1:]])
    ok = all(x['loaded'] and x['ids'] == reference['ids'] and x['logits_sha'] == ref_hash for x in records.values())
    print(now(), case, 'MATCH' if ok else 'MISMATCH', ref_hash, flush=True)
    return ok


def trial(args, folder, mode, order, r, initial, fixed):
    outputs = []
    for i, arm in enumerate(order):
        if i:
            time.sleep(10)
        dest = folder/str(i+1)
        dest.mkdir()
        label = mode+('-updated' if arm == 'B' else '')
        base = CANDIDATE if mode == 'les' else OFFICIAL
        args.build = base.parent
        args.les_update = fixed.parent if arm == 'B' else None
        args.pair = {mode:BUILDS[base][1], mode+'-updated':REVISION}
        args.suite = mode != 'plain'
        args.verbosity = 5 if mode == 'les' else 4
        result = compare.launch(args, dest, 't8', r, label, initial)
        cmd = json.loads((dest/'commands.jsonl').read_text())['cmd']
        check(cmd[cmd.index('-m')+1] == str(args.models/(bench.PACKED if mode=='les' else bench.ORIGINAL)), 'model')
        check(('--moe-slot-bank' in cmd) == (mode=='les') and ('--moe-cache-mib' in cmd) == (mode=='official'), 'mode')
        check(re.search(r'\b0\s+swaps\b', (dest/(label+'.time')).read_text()), 'swapped')
        if mode == 'official':
            check(result['mc_slots']==2252 and result['reader']=='staged', 'cache')
        outputs.append((dest/(label+'.out')).read_bytes())
    return outputs[0] == outputs[1]


def run(args, order, fixed):
    if order[0][0] == 'check':
        ubatch.VERSIONS['p01'] = fixed
        ubatch.build(args.output, 'p01', fixed)
    initial = start(args)
    passed = True
    for index,(mode, spec, r) in enumerate(order):
        if index:
            time.sleep(30 if spec=='long_4k' else 90 if mode!='check' and r==0 else 10)
        for attempt in range(1,4):
            folder = args.output/f'{index:03}.{mode}.{spec}.r{r}.a{attempt}'
            folder.mkdir()
            print(now(), folder.name, flush=True)
            try:
                if mode == 'check':
                    ok = verify(args, folder, spec, initial)
                else:
                    ok = trial(args, folder, mode, spec, r, initial, fixed)
                (folder/('complete' if ok else 'mismatch')).write_text(now()+'\n')
                passed &= ok
                break
            except bench.MemoryStop as exc:
                (folder/'pressure').write_text(str(exc)+'\n')
                if attempt == 3:
                    raise
                time.sleep(60)
                initial = start(args)
    check(passed, 'at least one output differed or failed to load')
    print(now(),'COMPLETE',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('build',type=Path)
    p.add_argument('manifest')
    p.add_argument('suite',choices=['check','paths','cache'])
    opts = p.parse_args()
    fixed = opts.build/'les'
    BUILDS[fixed] = (ROOT/'les-stable23-1229', REVISION, opts.manifest)
    if opts.suite == 'check':
        paths = (fixed,)
        order = [('check',key,0) for key in REFERENCES]
    elif opts.suite == 'cache':
        paths = (OFFICIAL,fixed)
        # A is upstream. The two same-build pairs measure repeatability under identical settings.
        order = [('official',pair,r) for r,pair in enumerate(('AB','BA','AB','AA','BB','AB','BA'))]
    else:
        paths = (OFFICIAL,CANDIDATE,fixed)
        order = [(mode,pair,r) for mode in ('plain','les') for r,pair in enumerate(('AB','BA','AB'))]
    with setup(opts.output, paths, order) as args:
        run(args, order, fixed)
