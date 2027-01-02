"""Run the original 33 SPEED-Bench pairs on the M5, once per model."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time

import requests
import speed_pair as sp
from compare import ROOT, SUPPORT, bench, check, read
from les_smoke import paths
from pr44_control import pages
import tiers

SOURCE = ROOT/'lesgemma.lRrQ4TRx'
DATA = ROOT/'lesspeeddata.FVXvzaQT'
PRODUCT = 'c7bd0c36eb2ba2d3abebbd725683b5a41d5fa085'
TREE = '7e85486f255119b581c97e93ed8e6ea7da2212eb'
RUNNER = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SOURCE/'official/tools/server/bench/speed-bench'))
import speed_bench as client


def plan(name):
    if name == 'minicpm5':
        # One dense layer, then 27 routed layers. The two down types have separate banks.
        widths = [67 + (i+1)*13//27 - i*13//27 for i in range(27)]
        q6 = {1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27}
        resident = 160*(3*589824+860160)
        resident += sum((w+8)*(2039808 if i in q6 else 1769472) for i,w in enumerate(widths,1))
        return dict(request=4096,bank=160,gpu=29,slots=2258,official=4094.25,les=resident/2**20,widths=widths)
    # Match actual device slots, including all prefill banks and prefetch slots.
    if name == 'qwen36':
        # Same 40-layer expert geometry as V4.7. Normal decode skips the MTP block.
        return dict(tiers.plan(4096),bank=256,gpu=42,slots=2252)
    if name == 'qwen4':
        widths = [46 + (i+1)*11//40 - i*11//40 for i in range(40)]
        # Upstream allocates one extra slot after the 2426 populated slots.
        slots = 2426
        mib = (slots+1)*1.6875
        check(sum(widths)+40*8+256==slots+1,'Qwen4 slots')
        return dict(request=4096,bank=256,gpu=41,slots=slots,official=mib,les=mib,widths=widths)
    check(name=='gemma4','unknown model')
    # Fused gate/up and the two down quantizations have independent shared banks.
    widths = [22 + (i+1)*4//30 - i*4//30 for i in range(30)]
    strides = [4336640 if i<7 or i%3==0 else 3593216 for i in range(30)]
    resident = 128*(2230272+1362944+2106368)
    resident += sum((w+8)*size + 4*(128+w+8) for w,size in zip(widths,strides))
    return dict(request=4096,bank=128,gpu=31,slots=1087,official=4091.91,les=resident/2**20,widths=widths)


def identity(files):
    ids={}
    for path in files:
        check(not path.is_symlink() and path.is_file(),'weight file '+str(path))
        st=path.stat()
        ids[str(path)]=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
    return ids


def cache_action(args,mode):
    # Include the metadata-only first shard of Qwen4 and both tensor shards.
    check(bench.idle() and identity(args.weights)==args.files,'busy device or changed model')
    return pages(args.helper,mode,args.weights)


def verify(args):
    check(read('sysctl','-n','machdep.cpu.brand_string')=='Apple M5' and
          int(read('sysctl','-n','hw.memsize'))==32*2**30 and 'AC Power' in read('pmset','-g','batt'),'host')
    check(bench.idle(),'competing model')
    check(read('git','-C',str(args.harness),'rev-parse','HEAD')==sp.SUPPORT and
          not read('git','-C',str(args.harness),'status','--porcelain'),'support changed')
    check(not read('git','-C',str(RUNNER),'status','--porcelain'),'dirty runner')
    check((args.build/'compile.rc').read_text().strip()=='0','build failed')
    programs={}
    for arm,rev in sp.REVS.items():
        d=args.build/arm
        src=SOURCE/('src' if arm=='les' else 'official')
        check((d/'revision').read_text().strip()==read('git','-C',str(src),'rev-parse','HEAD')==rev and
              (d/'tree').read_text().strip()==sp.TREES[arm] and not read('git','-C',str(src),'status','--porcelain'),arm)
        cfg=(d/'build/CMakeCache.txt').read_text().splitlines()
        for flag in ('CMAKE_BUILD_TYPE:STRING=Release','GGML_METAL:BOOL=ON','GGML_METAL_EMBED_LIBRARY:BOOL=ON',
                     'GGML_OPENMP_ENABLED:INTERNAL=ON','LLAMA_BUILD_SERVER:BOOL=ON','CMAKE_HOME_DIRECTORY:INTERNAL='+str(src)):
            check(flag in cfg,flag)
        programs[arm]={n:bench.sha(d/'build/bin'/n) for n in ('llama-server','libllama-server-impl.dylib',
                       'libllama.dylib','libggml-metal.dylib','libggml-cpu.dylib')}
    check(bench.sha(Path(client.__file__))==sp.CLIENT,'SPEED-Bench client')
    groups,index,skips=sp.load_samples(DATA,client)
    check(sp.digest(index)==sp.SELECTION and sum(x['turns'] for x in index)==53,'SPEED-Bench selection')
    order=[[s.category,s.id,list(sp.REVS)[::1 if i%2==0 else -1]] for i,s in
           enumerate(s for g in groups.values() for s in g)]
    cases = getattr(args,'cases',None)
    if cases:
        check(len(set(cases))==len(cases) and all(1<=n<=len(order) for n in cases),'case list')
        order=[[*order[n-1][:2],list(sp.REVS)[::1 if i%2==0 else -1]] for i,n in enumerate(cases)]
    args.original,args.packed=paths(getattr(args,'weights',SOURCE),args.name)
    shards=sorted(args.original.parent.glob('*.gguf')) if args.name=='qwen4' else [args.original]
    check(shards[0]==args.original and len(shards)==(3 if args.name=='qwen4' else 1),'shards')
    args.weights=shards+[args.packed]
    args.files=identity(args.weights)
    check(abs(args.entry['official']-args.entry['les'])<1.02,'expert budget')
    args.helper=args.output/'cache-pages'
    if not args.helper.exists():
        subprocess.run(['cc','-O2','-Wall','-Werror',str(SUPPORT/'cache-pages.c'),'-o',str(args.helper)],check=True)
    args.calibrations=len(list(args.output.glob('probe-*')))
    metadata=dict(model=args.name,device=args.device,revs=sp.REVS,trees=sp.TREES,build=str(args.build),manifests=programs,
                  files=args.files,order=order,inputs=index,skipped=skips,client=sp.CLIENT,selection=sp.SELECTION,
                  sources=sp.SOURCES,settings=sp.EXTRA,osl=sp.OSL,budget=args.entry,limit_mib=args.peak_limit)
    if cases:
        metadata['cases']=cases
    path=args.output/'metadata.json'
    if path.exists():
        check(json.loads(path.read_text())==metadata,'resume mismatch')
    else:
        sp.put(path,metadata)
    with (args.output/'invocations.jsonl').open('a') as f:
        print(json.dumps(dict(runner=read('git','-C',str(RUNNER),'rev-parse','HEAD'),time=bench.now(),argv=sys.argv)),file=f)
    sp.log('verified',args.name,len(order),'pairs',args.entry)
    return order,{s.id:s for group in groups.values() for s in group}


def report(args):
    rows=[]
    for mark in sorted(args.output.glob('*/complete.json')):
        pairing=json.loads(mark.read_text())
        item=dict(model=args.name,case=mark.parent.name,id=pairing['sample'],first=pairing['order'][0])
        both=[]
        for arm in sp.REVS:
            r=json.loads((mark.parent/arm/'result.json').read_text())
            both.append(r['turns'])
            pp,tg=r['result']['prompt_per_second'],r['result']['predicted_per_second']
            item.update({arm+'_'+k:v for k,v in dict(pp=pp,tg=tg,peak=r['peak_mib'],rss=r['rss_mib'],mib=r['cache']['mib'],
                        ssd_mib=r['ssd_mib'],slow=r['drive']['slow'],startup=r['startup_s']).items()})
        same=pairing['comparison']
        item.update(turns=len(same),same_input=sum(t['input'] for t in same),same_output=sum(t['output'] for t in same),
                    same_finish=sum(t['finish'] for t in same),same_tokens=sum(
                    all(x['usage'][s]==y['usage'][s] for s in ('prompt_tokens','completion_tokens')) for x,y in zip(*both)))
        rows.append(item)
    if not rows:
        return
    tmp=args.output/'pairs.csv.tmp'
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(args.output/'pairs.csv')
    result=dict(model=args.name,pairs=len(rows))
    for k in ('turns','same_input','same_output','same_finish','same_tokens'):
        result[k]=sum(r[k] for r in rows)
    for arm in sp.REVS:
        stats={}
        for k,op in [('pp',mean),('tg',mean),('peak',median),('rss',median),('ssd_mib',sum),('slow',sum)]:
            vals=[r[arm+'_'+k] for r in rows if r[arm+'_'+k] is not None]
            stats[k]=op(vals) if len(vals)==len(rows) else None
        stats['max_peak']=max(r[arm+'_peak'] for r in rows)
        stats['over8192']=sum(r[arm+'_peak']>8192 for r in rows)
        result[arm]=stats
    tmp=args.output/'summary.json.tmp'
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(args.output/'summary.json')


def run_read_pilot(args):
    order, samples = verify(args)
    if args.check_only:
        return

    initial = tiers.start(args)
    due = 0
    cases = [(2, (8, 2, 1)), (10, (2, 1, 8)), (24, (1, 8, 2))]
    for num, caps in cases:
        if args.name == 'gemma4':
            caps = caps[::-1]
        cat, sid, _ = order[num-1]
        sample = samples[sid]
        ref = args.build/args.name
        original, = ref.glob(f'{num-1:02}.{cat}.*/les/result.json')
        baseline = json.loads(original.read_text())
        check(baseline['rev'] == PRODUCT and baseline['sample'] == sid, 'wrong reference')
        for attempt in range(1, 4):
            try:
                results = {}
                for cap in caps:
                    sp.wait_until(due, f'before #{num} read={cap}')
                    folder = args.output/f'{num:02}.{cat}.a{attempt}.read{cap}'
                    folder.mkdir()
                    args.read_cap = cap
                    result = sp.launch(args, folder/'les', 'les', sample, initial)
                    same = sp.compare_results(baseline, result)
                    cache = result['cache']
                    steps = sum(t['timings']['predicted_n']-1 for t in result['turns'])
                    check(steps > 0, 'empty decode')
                    row = dict(case=num, cap=cap, steps=steps,
                               pp=result['result']['prompt_per_second'],
                               tg=result['result']['predicted_per_second'],
                               decode_ms=result['result']['predicted_ms'],
                               foreground=cache['miss_pred']+cache['miss_unpred'],
                               same_previous=all(t['output'] for t in same), cache=cache,
                               peak_mib=result['peak_mib'], ssd_mib=result['ssd_mib'])
                    results[cap] = result
                    sp.put(folder/'complete.json', row)
                    sp.log('RESULT', args.name, num, cap, steps, row['tg'],
                           cache['published'], cache['pf_used'], row['same_previous'])
                    due = result['end'] + 60 + (900 if result['drive']['slow'] else 0)
                for cap in (2, 1):
                    same = sp.compare_results(results[8], results[cap])
                    check(all(t['input'] and t['output'] and t['finish'] for t in same) and
                          [t['usage'] for t in results[8]['turns']] ==
                          [t['usage'] for t in results[cap]['turns']], 'cap response mismatch')
                sp.put(args.output/f'{num:02}.json', dict(case=num, sample=sid, caps=caps, attempt=attempt))
                sp.log('PASS', args.name, num, caps)
                break
            except bench.MemoryStop as exc:
                sp.put(args.output/f'pressure-{num}-{attempt}.json', dict(error=str(exc)))
                if attempt == 3:
                    raise
                sp.log('pressure, retry entire case after cooling', exc)
                due = time.time()+600
                initial = tiers.start(args)
    sp.log('FINISHED', args.name, '3/3')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('build',type=Path)
    parser.add_argument('model',choices=['qwen36','gemma4','qwen4','minicpm5'])
    parser.add_argument('--weights',type=Path,default=SOURCE)
    parser.add_argument('--cases',type=int,nargs='+')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--read-pilot',type=Path,help='fresh result directory for the LES read cap comparison')
    parser.add_argument('--qwen4-peak-mib',type=int,choices=[8192,10240],default=8192)
    a=parser.parse_args()
    build=a.build.resolve()
    output=(a.output or a.read_pilot or build).resolve()/a.model
    check(not a.cases or (a.output and not a.read_pilot),'subsets require a separate output directory')
    if a.read_pilot:
        check(a.model in ('qwen4','gemma4') and not output.exists(), 'expected fresh read pilot')
    output.mkdir(exist_ok=True)
    limit=a.qwen4_peak_mib if a.model=='qwen4' else 8192
    args=argparse.Namespace(device='M5',multi=True,harness=ROOT/'les-harness23-1229',build=build,output=output,
                            name=a.model,entry=plan(a.model),peak_limit=limit,check_only=a.check_only,report=report,
                            cases=a.cases,weights=a.weights.resolve())
    os.environ.update(NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
    sp.REVS['les']=PRODUCT
    sp.TREES['les']=TREE
    sp.bench,sp.tiers,sp.check,sp.requests,sp.client=bench,tiers,check,requests,client
    bench.cache_action=cache_action
    with (build/'active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.read_pilot:
            return run_read_pilot(args)
        if not a.check_only and not (output/'verified').exists():
            start=int((build/'compile.rc').stat().st_mtime)
            for last in build.glob('*/*/complete.json'):
                start=max(start,int(last.stat().st_mtime))
            (output/'verified').write_text(str(start)+'\n')
        sp.run(args,verify)
        if not a.check_only:
            report(args)
            check(len(list(output.glob('*/complete.json')))==(len(a.cases) if a.cases else 33),'missing pairs')


if __name__=='__main__':
    os.umask(0o077)
    main()
