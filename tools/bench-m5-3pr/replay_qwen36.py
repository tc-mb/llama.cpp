"""Compare two Qwen3.6 conversations with the frozen 33-case run, then inspect raw top candidates."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import speed_models as sm
from speed_models import ROOT, bench, check, client, requests, sp, tiers

CASES = (16, 18)
BUILD = ROOT/'lesspeedmulti.V5o23wKF'


def verify(args):
    order, samples = sm.verify(args)
    old = json.loads((BUILD/'qwen36/metadata.json').read_text())
    new = json.loads((args.output/'metadata.json').read_text())
    for key in ('files', 'manifests', 'revs', 'order', 'inputs', 'client', 'budget', 'limit_mib'):
        check(old[key] == new[key], 'reference changed: '+key)
    return [order[i-1] for i in CASES], samples


def trace_request(sample, url, folder):
    original = client.run_request
    turn = 0

    def traced(endpoint, model, messages, osl, extra_inputs, timeout):
        nonlocal turn
        turn += 1
        data, elapsed = original(endpoint, model, messages, osl,
                                 dict(extra_inputs, logprobs=True, top_logprobs=5,
                                      post_sampling_probs=False), timeout)
        scores = data['choices'][0]['logprobs']['content']
        check(len(scores) == data['usage']['completion_tokens'], 'missing token scores')
        compact = [[p['id'], [[q['id'], q['logprob']] for q in p['top_logprobs']]] for p in scores]
        sp.put(folder/f'scores-{turn}.json', compact)
        return data, elapsed

    client.run_request = traced
    try:
        return original_request(sample, url, folder)
    finally:
        client.run_request = original


def first_diff(folder, turn):
    a,b = [json.loads((folder/k/f'scores-{turn}.json').read_text()) for k in sp.REVS]
    out = {}
    for i,(x,y) in enumerate(zip(a,b),1):
        if x[1] != y[1] and not out:
            out['first_top5_change'] = i
        if x[0] != y[0]:
            out.update(token=i, official=x, les=y)
            break
    return out


def report(args):
    for mark in sorted(args.output.glob('*/complete.json')):
        folder = mark.parent
        dst = folder/'compare.json'
        if dst.exists():
            continue
        complete = json.loads(mark.read_text())
        num = CASES[int(folder.name[:2])]
        old, = (BUILD/'qwen36').glob(f'{num-1:02}.*.a*/complete.json')
        diff = dict(case=num, same=complete['comparison'])
        for arm in sp.REVS:
            here,ref = [json.loads((p/arm/'result.json').read_text()) for p in (folder,old.parent)]
            same = sp.compare_results(ref,here)
            diff[arm] = [v['output'] for v in same]
            check(all(v['input'] for v in same), 'prompt changed')
        if args.trace:
            diff['scores'] = [first_diff(folder,t+1) for t in range(len(diff['same']))]
        sp.put(dst,diff)
        sp.log('COMPARE',json.dumps(diff))


original_request = sp.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--trace',action='store_true')
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir()
    args.device, args.name, args.build = 'M5','qwen36',BUILD
    args.multi, args.check_only = True, False
    args.entry, args.peak_limit = sm.plan(args.name), 8192
    args.harness, args.report = ROOT/'les-harness23-1229',report
    os.environ.update(NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
    sp.REVS['les'],sp.TREES['les'] = sm.PRODUCT,sm.TREE
    sp.bench,sp.tiers,sp.check,sp.requests,sp.client = bench,tiers,check,requests,client
    bench.cache_action = sm.cache_action
    if args.trace:
        sp.request = trace_request
    with (BUILD/'active.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (args.output/'verified').write_text(str(int((BUILD/'qwen36-run01.rc').stat().st_mtime)))
        sp.run(args, verify)
        check(len(list(args.output.glob('*/compare.json'))) == len(CASES),'missing comparison')


if __name__ == '__main__':
    os.umask(0o077)
    main()
