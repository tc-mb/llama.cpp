"""Small, cold-start, paired MoE comparisons on the original LES prompts."""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from compare import ROOT, SUPPORT, bench, check, now, read
from les_smoke import UPSTREAM, budget, command, paths
from pr44_control import pages

REV = 'c7bd0c36eb2ba2d3abebbd725683b5a41d5fa085'
PROMPTS = ('t8', 't1', 'long_4k')
MODELS = ('qwen36', 'gemma4', 'qwen4')


def clear(helper, files):
    for i in range(3):
        pages(helper, 'evict', files)
        pre = pages(helper, 'inspect', files)
        if bench.empty(pre):
            return pre
        time.sleep(1)
    raise RuntimeError('residual model pages')


def result(folder, arm, record):
    log = (folder/(arm+'.log')).read_text(errors='replace')
    check('MTL0 (Apple M5)' in log and not re.search(
        'F_NOCACHE .*failed|failed to set F_NOCACHE|direct I/O read failed|disabled after a failed read|'
        'MoE host cache size =|out of memory|fallback to shared bank|failed to decode', log, re.I), 'backend')
    if arm == 'official':
        check('direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)' in log and
              re.search(r'direct I/O: [1-9][\d.]* MiB read',log), 'missing official reads')
        record['cache'] = float(re.search(r'MoE cache size =\s*([\d.]+) MiB',log)[1])
    else:
        check('bypass (F_NOCACHE=1)' in log and 'preadv=on' in log,'missing LES direct I/O')
        record['used'] = sum(map(int,re.findall(r'\bpf_used=(\d+)',log)))
        check(record['used'] > 0, 'no consumed prefetch')
        record['cache'] = float(re.search(r'MoE slot bank \d+ groups, ([\d.]+) MiB planned',log)[1])
    for k,stage in [('pp','prompt eval'),('tg','eval')]:
        v = re.search(r'(?<!prompt )\b'+stage+r' time\s*=\s*([\d.]+) ms /\s*(\d+) (?:runs|tokens)', log)
        check(v, 'missing '+stage)
        record[k+'_ms'], record[k+'_n'] = float(v[1]), int(v[2])
        record[k] = 1000*int(v[2])/float(v[1])
    check(record['tg_n']==127 and (folder/(arm+'.out')).read_bytes().strip(), 'generation')
    perf = (folder/(arm+'.time')).read_text()
    record['rss'] = int(re.search(r'(\d+)\s+maximum resident set size',perf)[1])/2**20
    (folder/(arm+'.json')).write_text(json.dumps(record,indent=2)+'\n')
    print(arm, 'pp %.2f tg %.2f peak %.1f cache %.2f' %
          (record['pp'],record['tg'],record['peak'],record['cache']),flush=True)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--models',nargs='+',choices=MODELS,required=True)
    p.add_argument('--prompts',nargs='+',choices=PROMPTS,default=PROMPTS)
    p.add_argument('--qwen4-peak-mib',type=int,default=8192,choices=[8192,10240])
    p.add_argument('--cache-mib',type=int,default=4096)
    a = p.parse_args()
    build, out = a.build.resolve(), a.out.resolve()
    check(build.parent==out.parent==ROOT and not any(out.iterdir()), 'fresh output')
    check(read('sysctl','-n','machdep.cpu.brand_string') == 'Apple M5' and 'AC Power' in read('pmset','-g','batt'), 'host')
    for k,rev in [('official',UPSTREAM),('src',REV)]:
        check((build/(k+'.rev')).read_text().strip()==read('git','-C',str(build/k),'rev-parse','HEAD')==rev,'build')
        check(not read('git','-C',str(build/k),'status','--porcelain'),'dirty product')
    sys.path.insert(0,str(build/'src/gguf-py'))
    inputs = ROOT/'les-inputs-20261228'
    manifest = json.loads((inputs/'manifest.json').read_text())
    helper = out/'cache-pages'
    subprocess.run(['cc','-O2',str(SUPPORT/'cache-pages.c'),'-o',str(helper)],check=True)
    configs = {}
    for model in a.models:
        orig, packed = paths(build,model)
        files = sorted(orig.parent.glob('*.gguf')) if model=='qwen4' else [orig]
        check(len(files)==(3 if model=='qwen4' else 1) and files[0]==orig,'shards')
        configs[model] = (orig,packed,*budget(packed, a.cache_mib),files+[packed])
    initial = bench.stable()
    meta = dict(upstream=UPSTREAM,les=REV,runner=read('git','rev-parse','HEAD'),initial=initial,
                models=a.models,prompts=a.prompts,cache_mib=a.cache_mib,qwen4_limit=a.qwen4_peak_mib)
    (out/'setup.json').write_text(json.dumps(meta,indent=2)+'\n')
    last = None
    for name in a.prompts:
        prompt = inputs/(name+'.txt')
        check(bench.sha(prompt)==manifest['input'][prompt.name], 'input changed')
        for model in a.models:
            orig, packed, bank, widths, files = configs[model]
            order = ('official','src')
            if (MODELS.index(model)+PROMPTS.index(name))%2:
                order = order[::-1]
            cap = a.qwen4_peak_mib if model=='qwen4' else 8192
            for attempt in range(3):
                folder = out/f'{model}-{name}-{attempt}'
                folder.mkdir()
                print(now(),folder.name,order,flush=True)
                rows = {}
                try:
                    for arm in order:
                        if last:
                            time.sleep(35 if last=='long_4k' else 15)
                        bench.guard(bench.memory(),initial)
                        state = clear(helper, files)
                        cmd = command(build,arm,orig,packed,bank,widths,prompt,128,a.cache_mib)
                        rec = bench.measure(folder,arm,list(map(str,cmd)),initial,
                                            dict(model=model,case=name,pre=state,limit=cap),limit=cap)
                        bench.guard(bench.memory(),initial)
                        rows[arm] = result(folder,arm,rec)
                        last = name
                    break
                except bench.MemoryStop as e:
                    print('memory stop',e,flush=True)
                    if attempt==2:
                        raise
                    time.sleep(60)
                    initial = bench.stable()
            base,les = rows['official'],rows['src']
            check(base['pp_n']==les['pp_n'],'different tokenization')
            same = (folder/'official.out').read_bytes()==(folder/'src.out').read_bytes()
            pair = dict(model=model,case=name,cache_mib=a.cache_mib,match=same,**rows)
            with (out/'pairs.jsonl').open('a') as f:
                print(json.dumps(pair),file=f)
            print(now(),model,name,'matched',same,'decode %.3fx' % (les['tg']/base['tg']),flush=True)


if __name__ == '__main__':
    main()
