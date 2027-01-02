"""Short deterministic comparisons before the M5 multi-model benchmark."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

from compare import ROOT, bench, check, read

UPSTREAM = '2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5'
SOURCES = {
    'minicpm5': ('MiniCPM5-15B-A2.5B-Q4_K_M.gguf', 9115883936),
    'gemma4': ('google_gemma-4-26B-A4B-it-Q4_K_M.gguf', 17035039872),
    'qwen36': ('Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf', 22285080192),
}


def paths(run, name):
    if name == 'v47':
        return ROOT/'models'/bench.ORIGINAL, ROOT/'models'/bench.PACKED
    if name == 'qwen4':
        stem = 'Qwen4-35B-A3B-Q4_K_M'
        return ROOT/'models'/stem/(stem+'-00001-of-00003.gguf'), ROOT/'qwen4-pr44.flFvIPrg'/(stem+'-LES.gguf')
    file, size = SOURCES[name]
    source = run/file
    check(source.stat().st_size == size, 'incomplete '+file)
    return source, run/(name+'-les.gguf')


def budget(model, cache_mib=4096):
    from gguf import GGUFReader
    gguf = GGUFReader(model)
    fields = gguf.fields
    arch = fields['general.architecture'].contents()
    layers = json.loads(fields['les.moe.layout'].contents())['layers']
    mtp = fields.get(arch+'.nextn_predict_layers')
    if mtp and mtp.contents():
        end = fields[arch+'.block_count'].contents() - mtp.contents()
        layers = [l for l in layers if l['layer'] < end]
    bank = int(layers[0]['n_expert'])
    check(all(l['n_expert_used'] == 8 for l in layers), 'expected top-8')
    sizes = {}
    strides = []
    for layer in layers:
        group, = layer['groups']
        strides.append(group['expert_stride'])
        for p in group['tensors']:
            sizes[p['tensor_family'],p['type'],tuple(p['ne'])] = p['bytes_per_expert']
    # One shared prefill bank per compatible projection. Distribute leftover slots over layers.
    available = cache_mib*2**20 - bank*sum(sizes.values())
    base, remainder = divmod(available, sum(strides))
    extra = round(len(layers)*remainder / sum(strides))
    width = base - 8
    check(8 <= width < bank, 'unexpected window size')
    windows = [width + (i+1)*extra//len(layers) - i*extra//len(layers) for i in range(len(layers))]
    return bank, windows


def command(run, k, original, packed, bank, widths, prompt, steps, cache_mib=4096):
    bindir = run/('build-'+k)/'bin'
    env = [f'DYLD_LIBRARY_PATH={bindir}:{Path.home()}/.local/libomp/lib','GGML_METAL_SHARED_BUFFERS_ENABLE=1']
    if k == 'official':
        env += ['LLAMA_MOE_CACHE_DIRECT_IO=1']
        flags = ['-m',original,'-cmoe','-lm','mmap','--moe-cache-mib',str(cache_mib),'--moe-cache-cpu-share','0','--moe-cache-host-mib','0']
    else:
        env += ['LLAMA_MOE_F_NOCACHE=1','LLAMA_MOE_IO_PRIORITY=1','LLAMA_MOE_ADAPT_READ=1','LLAMA_MOE_RETAIN_REUSE=1',
                'LLAMA_MOE_LAYER_WINDOWS='+','.join(f'{i}:{w}' for i,w in enumerate(widths))]
        flags = ['-m',packed,'--moe-slot-bank',bank,'--moe-decode-window',min(widths),'--moe-prefill-resident','32']
    cmd = [bindir/'llama-completion','-f',prompt,'-c',8192,'-b',512,'-ub',512,'-ngl',99,'-fa','on','-nr','--fit','off',
           '-t',4,'-tb',4,'-s',42,'--temp',0,'-n',steps,'--ignore-eos','-st','--no-jinja','--no-conversation',
           '--no-display-prompt','--perf','-lv',4]
    return env+cmd+flags


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('stage', choices=['pack','verify','pair'])
    p.add_argument('model', choices=['v47','qwen4',*SOURCES])
    p.add_argument('--weights', type=Path)
    p.add_argument('case', type=Path)
    args = p.parse_args()
    run, name, case = args.run.resolve(), args.model, args.case.resolve()
    weights = args.weights.resolve() if args.weights else run
    check(run.parent == weights.parent == ROOT and case.parent == weights and not any(case.iterdir()), 'output directory')
    check(read('sysctl','-n','machdep.cpu.brand_string') == 'Apple M5' and 'AC Power' in read('pmset','-g','batt'), 'machine')
    original, packed = paths(weights, name)
    revisions = {k: read('git','-C',str(run/k),'rev-parse','HEAD') for k in ['src','official']}
    check(revisions['official'] == UPSTREAM, 'official revision')
    initial = bench.stable()

    def execute(label, cmd):
        rec = bench.measure(case, label, list(map(str,cmd)), initial, revisions, limit=8192)
        bench.guard(bench.memory(), initial)
        (case/(label+'.json')).write_text(json.dumps(rec, indent=2)+'\n')
        print(name, label, 'peak MiB', round(rec['peak'],1), flush=True)
        return (case/(label+'.out')).read_bytes()

    if args.stage != 'pair':
        check(name in SOURCES, 'use existing verified weights')
        script = [sys.executable,'-B',run/'src/tools/moe/convert_les_gguf.py']
        if args.stage == 'pack':
            check(not packed.exists(), 'packed output exists')
            execute('pack', script+['pack','--model',original,'--out',packed])
        out = execute('verify', script+['verify','--model',original,'--packed',packed])
        check(b'byte-identical' in out, 'unverified')
        print(out.decode(), flush=True)
        return

    check((run/'build.rc').read_text().strip() == '0', 'build failed')
    for k,rev in revisions.items():
        check((run/(k+'.rev')).read_text().strip() == rev, 'binary revision')
        check(not read('git','-C',str(run/k),'status','--porcelain'), 'dirty source')
    sys.path.insert(0, str(run/'src/gguf-py'))
    bank, widths = budget(packed)
    print(name, bank, widths, flush=True)
    prompt = ROOT/'les-inputs-20261228/t8.txt'
    outputs = []
    counts = []
    for k in ['official','src']:
        if k == 'src':
            time.sleep(15)
        outputs.append(execute(k,command(run, k, original, packed, bank, widths, prompt, 64)))
        log = (case/(k+'.log')).read_text(errors='replace')
        check('MTL0 (Apple M5)' in log and not re.search('F_NOCACHE .*failed|failed to set F_NOCACHE|direct I/O read failed|'
              'out of memory|fallback to shared bank|failed to decode|disabled after a failed read', log, re.I), 'backend')
        check(re.search(r'(?<!prompt )\beval time\s*=.*?/\s*63 runs',log), 'decode steps')
        counts.append(int(re.search(r'prompt eval time\s*=.*?/\s*(\d+) tokens',log)[1]))
        if k == 'official':
            check('direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)' in log and
                  any(float(n)>0 for n in re.findall(r'direct I/O: ([\d.]+) MiB read',log)), 'missing official reads')
        else:
            check('bypass (F_NOCACHE=1)' in log and 'preadv=on' in log, 'missing LES direct I/O')
            used = [int(n) for n in re.findall(r'\bpf_used=(\d+)',log)]
            check(any(used), 'no consumed prefetch')
    check(counts[0] == counts[1] and outputs[0].strip() and outputs[0] == outputs[1], 'output mismatch')
    print(name, 'matched',len(outputs[0]),'bytes, prompt',counts[0],'tokens, generated 64, pf_used',used,flush=True)


if __name__ == '__main__':
    main()
