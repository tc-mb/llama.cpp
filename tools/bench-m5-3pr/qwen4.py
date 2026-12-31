"""Reproduce the Qwen4 split mmap vs LES comparison on the M5."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from compare import ROOT, bench, check, dump, now, read, sha


MODEL = 'Qwen4-35B-A3B-Q4_K_M'
FIRST = ROOT/'models'/MODEL/(MODEL+'-00001-of-00003.gguf')
PROMPTS = {
    1: ('2b50592ba233a86b5e2f2d708edcc0d5f81061431820f696f67debd2df399eef', 195),
    2: ('294ab9351f8dcfcc6e2ec369f314bb38b2a43ac57db1fbb43f6b18f9f3edb47d', 55),
    3: ('6e9d4eb5b537879d2a060f162f18ff98b838895c7ef4addf8bdedca370a9b465', 4112),
}


def validate(build):
    check(build.parent == ROOT and not build.is_symlink(), 'build directory')
    check('AC Power' in read('pmset', '-g', 'batt') and read('sysctl', '-n', 'machdep.cpu.brand_string') == 'Apple M5', 'host')
    check(not read('git', 'status', '--porcelain'), 'dirty harness')
    source = str(build/'src')
    rev = read('git', '-C', source, 'rev-parse', 'HEAD')
    check(rev == (build/'revision').read_text().strip() and not read('git', '-C', source, 'status', '--porcelain'), 'source version')
    check((build/'build.rc').read_text().strip() == '0', 'build failed')
    subprocess.run(['shasum', '-a', '256', '-c', 'binaries.sha256'], cwd=build, check=True)
    check('GGML_OPENMP_ENABLED:INTERNAL=ON' in (build/'build/CMakeCache.txt').read_text(), 'OpenMP')
    check('802 byte-identical' in (build/'stream/verify.out').read_text() and
          (build/'stream/exit-code').read_text().strip() == '0', 'unverified weights')
    return rev


def command(build, case, mode):
    bindir = build/'build/bin'
    prompt = build/'inputs'/f'case{case}.txt'
    check(sha(prompt) == PROMPTS[case][0], 'prompt changed')
    model = FIRST if mode == 'mmap' else build/(MODEL+'-LES.gguf')
    cmd = [f'DYLD_LIBRARY_PATH={bindir}:{Path.home()}/.local/libomp/lib', 'GGML_METAL_SHARED_BUFFERS_ENABLE=1']
    if mode != 'mmap':
        cmd.append('LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8')
    if mode == 'direct':
        cmd.append('LLAMA_MOE_F_NOCACHE=1')
    cmd += [str(bindir/'llama-completion'), '-f', str(prompt), '-c', '8192' if case == 3 else '4096',
            '-n', '128', '--ignore-eos', '--temp', '0', '-s', '42', '--fit', 'off', '-b', '512', '-ub', '512',
            '--perf', '-lv', '4', '-st', '-nr', '-t', '4', '-tb', '4', '-ngl', '99',
            '--no-jinja', '--no-conversation', '--no-display-prompt', '-m', str(model)]
    if mode != 'mmap':
        cmd += ['--moe-slot-bank', '256', '--moe-decode-window', '80', '--moe-prefill-resident', '32']
    return cmd


def metrics(folder, case, mode):
    log = (folder/(mode+'.log')).read_text()
    perf = (folder/(mode+'.time')).read_text()
    check('MTL0 (Apple M5)' in log and 'offloaded 41/41' in log and 'load_mode = mmap' in log, 'Metal or mmap')
    check('MoE cache size =' not in log and 'fallback to shared bank' not in log, 'cache path')
    check(re.search(r'\b0\s+swaps\b', perf), 'swapped')
    out = {'rss': int(re.search(r'(\d+)\s+maximum resident set size', perf)[1])/2**20}
    for key, stage, count in [('pp', 'prompt eval', PROMPTS[case][1]), ('tg', 'eval', 127)]:
        match = re.search(r'(?<!prompt )\b'+stage+r' time\s*=\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs).*?([\d.]+) tokens per second', log)
        check(match and int(match[2]) == count, 'unexpected '+key+' tokens')
        out.update({key: float(match[3]), key+'_ms': float(match[1]), key+'_n': int(match[2])})
    if mode == 'mmap':
        check('MoE slot bank' not in log and 'lookahead-prefetch:' not in log, 'unexpected LES')
    else:
        policy = 'bypass (F_NOCACHE=1)' if mode == 'direct' else 'auto (prefill bypass, decode page cache)'
        for s in ('6372.00 MiB planned', 'decode windows c=80', 'pack_layers=40/40 bank=256',
                  'prefill-resident: on up to 32', 'lookahead-prefetch: on depth=8 read=8',
                  'experts page cache policy: '+policy):
            check(s in log, 'missing '+s)
        check('F_NOCACHE toggle failed' not in log, 'I/O policy failed')
        report = re.search(r'lookahead-prefetch: armed=[^\n]+', log)
        counts = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', report[0])}
        check(counts['published'] and counts['pf_used'], 'no consumed predictions')
        out.update(counts)
    return out


def main(args):
    rev = validate(args.build)
    initial = bench.stable()
    dump(args.output/'metadata.json', dict(revision=rev, runner=read('git','rev-parse','HEAD'), start=initial,
                                         cases=args.cases, rounds=args.rounds, mode=args.mode))
    last = None
    for case in args.cases:
        for r in range(args.rounds+1):
            order = ('mmap', args.mode) if r % 2 == 0 else (args.mode, 'mmap')
            for attempt in range(1,4):
                dest = args.output/f'case{case}.r{r}.a{attempt}'
                dest.mkdir()
                try:
                    for mode in order:
                        if last is not None:
                            time.sleep(90 if last != case else 30 if case == 3 else 10)
                        last = case
                        print(now(), dest.name, mode, flush=True)
                        res = bench.measure(dest, mode, command(args.build, case, mode), initial,
                                            dict(revision=rev, case=case, mode=mode, round=r))
                        res.update(metrics(dest, case, mode))
                        dump(dest/(mode+'.json'), res)
                        print(now(), mode, res['pp'], res['tg'], round(res['peak']), res['sha'][:12], flush=True)
                    output = (dest/'mmap.out').read_bytes()
                    check(output and output == (dest/(args.mode+'.out')).read_bytes(), 'generation mismatch')
                    (dest/'complete').write_text(now()+'\n')
                    break
                except bench.MemoryStop as exc:
                    (dest/'pressure').write_text(str(exc)+'\n')
                    print(now(), str(exc), flush=True)
                    if attempt == 3:
                        raise
                    time.sleep(60)
                    initial = bench.stable()
    print(now(), 'COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('build', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cases', type=int, nargs='+', choices=PROMPTS, default=[1,2,3])
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--mode', choices=('auto','direct'), default='auto')
    main(parser.parse_args())
