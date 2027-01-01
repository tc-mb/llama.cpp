"""Qwen3.6 diagnostic only. Toggle the Metal MoE kernel at 32 rows on one LES binary."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import time
from collections import Counter

import replay_qwen36 as replay
from replay_qwen36 import ROOT, bench, check, client, sm, sp, requests, tiers


base_command = sp.command


def command(args, folder, arm, port):
    cmd = base_command(args, folder, arm, port)
    if args.mv32:
        check(arm == 'les', 'override for LES only')
        cmd.insert(cmd.index('/usr/bin/env')+1, 'LES_PROBE_MV32=1')
    return cmd


def kernel_counts(folder):
    text = (folder/'server.log').read_text(errors='replace')
    return dict(Counter(re.findall(r'q36-probe slots=\d+ rows=32 normal=\w+ actual=\w+', text)))


def scores(dest, r):
    text = (dest/'server.log').read_text(errors='replace')
    lines = re.findall(r'q36-score ([^\n]+)',text)
    groups = []
    for line in lines:
        z = line.split()
        if int(z[0]) == 1:
            groups.append([])
        check(len(z)==12 and int(z[0]) == len(groups[-1])+1, 'non-contiguous scores')
        groups[-1].append([int(z[1]), [[int(z[k]),float(z[k+1])] for k in range(2,12,2)]])
    check([len(g) for g in groups]==[t['usage']['completion_tokens'] for t in r['turns']], 'score coverage')
    for i, rows in enumerate(groups,1):
        sp.put(dest/f'scores-{i}.json', rows)


def matches(path, ref):
    a,b = [json.loads((p/'result.json').read_text()) for p in (path,ref)]
    same = sp.compare_results(a,b)
    check(all(t['input'] for t in same), 'inputs changed')
    out = []
    for i,t in enumerate(same,1):
        row = dict(same_message=t['output'])
        if (ref/f'scores-{i}.json').exists():
            sc,rc = [json.loads((p/f'scores-{i}.json').read_text()) for p in (path,ref)]
            first = next((j for j,(x,y) in enumerate(zip(sc,rc),1) if x[0] != y[0]), None)
            row.update(first_token_change=first, same_ids=[v[0] for v in sc]==[v[0] for v in rc],
                       same_scores=sc==rc)
        out.append(row)
    return out


def run(args):
    pairs, samples = replay.verify(args)
    for arm,rev in sp.REVS.items():
        check((args.probe/arm/'revision').read_text().strip()==rev, arm)
    args.build = args.probe
    sp.command = command
    initial = tiers.start(args)
    due = 0
    for index,(_,sid,_) in enumerate(pairs):
        num = replay.CASES[index]
        ref, = args.reference.glob(f'{index:02}.reasoning.a*/compare.json')
        for attempt in range(1,4):
            root = args.output/f'{num:02}.a{attempt}'
            root.mkdir()
            try:
                for name in ('official','les','les_mv32'):
                    sp.wait_until(due, name)
                    args.mv32 = name == 'les_mv32'
                    arm = 'les' if args.mv32 else name
                    dest = root/name
                    r = sp.launch(args, dest, arm, samples[sid], initial)
                    due = r['end'] + 60 + (900 if r['drive']['slow'] else 0)
                    scores(dest, r)
                    counts = kernel_counts(dest)
                    check(counts, 'missing 32-row kernel logs')
                    row = dict(case=num, mode=name, kernels=counts, peak=r['peak_mib'],
                               vs_official=matches(dest,ref.parent/'official'),
                               vs_les=matches(dest,ref.parent/'les'))
                    if name != 'official':
                        row['vs_official_probe'] = matches(dest,root/'official')
                    sp.put(dest/'comparison.json',row)
                    sp.log('CONTROL', json.dumps(row))
                sp.put(root/'complete.json',dict(case=num))
                break
            except bench.MemoryStop as exc:
                sp.put(root/'pressure.json',dict(message=str(exc)))
                if attempt == 3:
                    raise
                due=time.time()+600
                initial=tiers.start(args)
    sp.log('FINISHED metal32')


if __name__ == '__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    for key in ('probe','reference','output'):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    a.output.mkdir()
    a.device,a.name,a.build='M5','qwen36',replay.BUILD
    a.multi,a.check_only=True,False
    a.entry,a.peak_limit=sm.plan(a.name),8192
    a.harness=ROOT/'les-harness23-1229'
    os.environ.update(NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
    sp.REVS['les'],sp.TREES['les']=sm.PRODUCT,sm.TREE
    sp.bench,sp.tiers,sp.check,sp.requests,sp.client=bench,tiers,check,requests,client
    bench.cache_action=sm.cache_action
    with (replay.BUILD/'active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)
