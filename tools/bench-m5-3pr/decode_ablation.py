"""M5 decode-only lookahead pilot and matched upstream control."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import speed_pair as sp

ROOT = Path('/Users/c/experiments')
BASE = '93c99f1601307ee9ea5c2bb5a8139d90a37e8da6'
TREE = '410566f1220240fa71ed4d0fd58a0a77e229fef3'
BUILD_REV = '9dc7597a413f7ffdaafe567a33b32ba42715dfc4'
OLD = ROOT/'lesspeed33.6VUlOzKA'
AFTER_BUILD = 180
GAP = 60
COOL = 600


def counters(line):
    return {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)}


def ablation_stats(args, text, info, total):
    mode=args.decode_mode
    check(len(total)==1 and float(total[0][1])>0, 'missing I/O totals')
    slots=sum(args.entry['widths'])+40*8
    for marker in (f'decode-ablation: mode={mode}', 'window covers batch width 1..1 ',
                   f'x 40 layers = {slots} slots including prefetch', 'prefill_prefetch=on',
                   'lookahead-split: read=8 predict=1', 'up to 32 experts/layer'):
        check(marker in text, 'missing '+marker)
    end,=re.findall(r'decode-ablation: requests=.*$',text,re.M)
    stats=counters(end)
    check(stats['prefill_handoffs']>0,'no prefill handoffs')
    check(stats['demand_bytes']>0 and stats['requests']>stats['misses']>0,'empty demand counters')
    if mode=='C':
        # The existing worker omits its report when it was never armed.
        check(not info and stats['background_bytes']==stats['predictions']==stats['protected']==0,
              'decode lookahead unexpectedly active')
    else:
        check(len(info)==1, 'absent or duplicate lookahead report')
        stats.update(counters(info[0]))
        check(stats['predictions']==stats['protected']>0,'prediction handoff mismatch')
        check(stats['miss_pred']+stats['miss_unpred']==stats['misses'],'main read mismatch')
        if mode=='A':
            check(stats['background_bytes']>0 and stats['published']>=stats['pf_used']>0,
                  'predictions never consumed')
        else:
            check(stats['predict_only']>0 and stats['background_bytes']==stats['read']==stats['published']
                  ==stats['pf_used']==stats['armed']==0,'predict-only issued reads')
    return dict(mib=4093.17,read_mib=float(total[0][1]),mode=mode,**stats)


def verify(args):
    read=bench.read
    repo=Path(__file__).resolve().parents[2]
    check(repo==ROOT/'mc3-bench' and not read('git','-C',str(repo),'status','--porcelain'),'runner worktree')
    check(read('sysctl','-n','machdep.cpu.brand_string')=='Apple M5' and
          int(read('sysctl','-n','hw.memsize'))==32*2**30 and 'AC Power' in read('pmset','-g','batt'),'host')
    check(bench.idle(),'model in use')
    check(read('git','-C',str(args.harness),'rev-parse','HEAD')==sp.SUPPORT and
          not read('git','-C',str(args.harness),'status','--porcelain'),'support changed')
    d=args.build/args.arm
    patch = 'official-decode.patch' if args.official else 'decode-ablation.patch'
    measured = 'llama-moe-cache.cpp' if args.official else 'llama-moe-slot.cpp'
    build_rev = (args.build/'build-revision').read_text().strip()
    if not args.official:
        check(build_rev==BUILD_REV, 'LES build revision')
    for file,value in [(args.build/'build-exit','0'),
                       (d/'revision',sp.REVS[args.arm]),(d/'tree',sp.TREES[args.arm]),
                       (d/'patch',read('git','hash-object',str(Path(__file__).with_name(patch)))),
                       (d/'slot',read('git','hash-object',str(d/'src/src'/measured)))]:
        check(file.read_text().strip()==value, 'build identity '+file.name)
    cfg=(d/'build/CMakeCache.txt').read_text().splitlines()
    for opt in ['CMAKE_BUILD_TYPE:STRING=Release','GGML_OPENMP_ENABLED:INTERNAL=ON','GGML_METAL:BOOL=ON',
                'GGML_METAL_EMBED_LIBRARY:BOOL=ON','LLAMA_BUILD_SERVER:BOOL=ON']:
        check(opt in cfg,opt)
    check(bench.sha(Path(client.__file__))==sp.CLIENT,'different SPEED-Bench client')
    args.models=sp.Models({bench.ORIGINAL:args.original,bench.PACKED:args.packed})
    args.files=bench.file_ids(args)
    stamps=(OLD/'identity').read_text().splitlines()
    ids=(OLD/'models.sha256').read_text().splitlines()
    for i,(key,path) in enumerate([('official',args.original),('les',args.packed)]):
        st=path.lstat()
        check(not path.is_symlink() and ids[i].split(maxsplit=1)==[sp.MODELS[key],str(path)]
              and stamps[i]==f'{st.st_dev} {st.st_ino} {st.st_size} {int(st.st_mtime)}','model changed')
    groups,index,_=sp.load_samples(args.data,client)
    check(sp.digest(index)==sp.SELECTION,'unexpected inputs')
    samples={s.id:s for g in groups.values() for s in g}
    args.helper=args.output/'cache-pages'
    if not args.helper.exists():
        subprocess.run(['/usr/bin/cc','-O2','-Wall','-Wextra','-Werror',str(args.support/'cache-pages.c'),
                        '-o',str(args.helper)],check=True)
    args.calibrations=len(list(args.output.glob('probe-*')))
    binaries={name:bench.sha(d/'build/bin'/name) for name in ['llama-server','libllama-server-impl.dylib',
              'libllama.dylib','libggml-cpu.dylib','libggml-metal.dylib']}
    chosen=[index[i-1] for i in args.cases]
    meta=dict(base=sp.REVS[args.arm],build_rev=build_rev,slot=(d/'slot').read_text().strip(),binaries=binaries,
              inputs=chosen,budget=args.entry,models=args.files,order=[list(r) for r in args.order],osl=sp.OSL,
              after_build=AFTER_BUILD,gap=GAP,cool=COOL,extra=sp.EXTRA,selection=sp.SELECTION)
    path=args.output/'metadata.json'
    if path.exists():
        check(json.loads(path.read_text())==meta,'resume mismatch')
    else:
        sp.put(path,meta)
    with (args.output/'invocations.jsonl').open('a') as stream:
        print(json.dumps(dict(argv=sys.argv,time=bench.now(),runner=read('git','-C',str(repo),'rev-parse','HEAD'))),
              file=stream)
    sp.log('verified',sp.REVS[args.arm],args.entry,[s['id'] for s in chosen])
    return [samples[s['id']] for s in chosen]


def signature(result):
    return [(x['input'],x['output'],x['content'],x['finish'],x['timings']['prompt_n'],
             x['timings']['predicted_n']) for x in result['turns']]


def summarize(r):
    c=r['cache']
    steps=sum(t['timings']['predicted_n']-1 for t in r['turns'])
    sec=sum(t['timings']['predicted_ms'] for t in r['turns'])/1000
    check(steps*320==c['requests'],'decode step count')
    check(c['predictions']==steps*(0 if c['mode']=='C' else 39),'prediction count')
    # In C no worker job ran; no prefetch could have been consumed.
    used=c.get('pf_used',0)
    return dict(mode=c['mode'],steps=steps,seconds=sec,tg=steps/sec,
                pp=r['result']['prompt_per_second'],requests=c['requests'],misses=c['misses'],
                no_main_pct=100*(1-c['misses']/c['requests']),
                reuse_pct=100*(1-(c['misses']+used)/c['requests']),pf_used=used,
                published=c.get('published',0),wait_hit=c.get('wait_hit',0),
                main_mib=c['demand_bytes']/2**20,bg_mib=c['background_bytes']/2**20,
                program_mib=c['read_mib'],ssd_mib=r['ssd_mib'],peak=r['peak_mib'],rss=r['rss_mib'],
                prefill_handoffs=c['prefill_handoffs'])


def official_summary(folder, result):
    # Each prompt here ends with a multi-token graph. Walk back from the last
    # turn so startup and warmup cannot be included in the decode byte count.
    log=(folder/'server.log').read_text(errors='replace')
    rows=[counters(line) for line in log.splitlines() if 'bench-snapshot:' in line]
    steps=hits=misses=demand=0
    seconds=0.0
    for turn in reversed(result['turns']):
        t=turn['timings']
        end=rows.pop()
        before=rows[-1]
        count=t['predicted_n']-1
        check(end['tokens']==1 and end['count']==count and before['tokens']>1,'decode run length')
        h=end['hits']-before['hits']
        m=end['misses']-before['misses']
        size=end['direct']-before['direct']
        check(h+m==count*320 and size==end['upload']-before['upload'] and size>0,'decode coverage')
        steps+=count
        hits+=h
        misses+=m
        demand+=size
        seconds+=t['predicted_ms']/1000
        prompt=t['prompt_n']
        while prompt>0:
            row=rows.pop()
            check(row['tokens']>1 and row['count']==1,'unexpected prompt graph')
            prompt-=row['tokens']
        check(prompt==0,'prompt token count')
    return dict(mode='moe-cache',steps=steps,seconds=seconds,tg=steps/seconds,
                requests=hits+misses,misses=misses,main_mib=demand/2**20,bg_mib=0,
                peak=result['peak_mib'],rss=result['rss_mib'],ssd_mib=result['ssd_mib'])


def run(args):
    selected=verify(args)
    if args.check_only:
        return
    due=(args.build/'build-exit').stat().st_mtime+AFTER_BUILD
    initial=tiers.start(args)
    for (num,order),sample in zip(args.order,selected):
        mark=args.output/(('control-' if args.official else 'triad-')+f'{num:02}.json')
        if mark.exists():
            due=json.loads(mark.read_text())['due']
            continue
        previous=list(args.output.glob(f'{num:02}.*.*/{args.arm}'))
        if previous:
            due=max(due,max(p.stat().st_mtime for p in previous)+GAP)
        first=1+max([int(p.parent.name.split('.')[1]) for p in previous]+[0])
        for attempt in range(first,first+3):
            results={}
            try:
                for mode in order:
                    sp.wait_until(due,f'before #{num} {mode}')
                    folder=args.output/f'{num:02}.{attempt}.{mode}'
                    folder.mkdir()
                    args.decode_mode=mode
                    result=sp.launch(args,folder/args.arm,args.arm,sample,initial)
                    row=official_summary(folder/args.arm,result) if args.official else summarize(result)
                    if results:
                        check(signature(result)==sig,'response mismatch')
                        check(row['prefill_handoffs']==handoffs,'prefill path changed')
                    elif not args.official:
                        sig=signature(result)
                        handoffs=row['prefill_handoffs']
                    results[mode]=row
                    gap=COOL if mode==order[-1] else GAP
                    due=result['end']+gap+(900 if result['drive']['slow'] else 0)
                    sp.put(folder/'complete.json',dict(summary=row,due=due))
                    sp.log('RESULT',num,mode,json.dumps(row))
                sp.put(mark,dict(num=num,id=sample.id,order=order,attempt=attempt,results=results,due=due))
                if args.official:
                    sp.log('CONTROL PASS',num)
                else:
                    sp.log('TRIAD PASS',num,'same outputs and prefill handoffs',order)
                break
            except bench.MemoryStop as exc:
                sp.put(args.output/f'pressure-{num}-{attempt}.json',dict(time=bench.now(),error=str(exc)))
                sp.log('memory stop, retry entire triad after cooling',exc)
                if attempt==first+2:
                    raise
                due=time.time()+COOL
                initial=tiers.start(args)
    sp.log('FINISHED',len(selected),'cases')


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('build',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--cases',type=int,nargs='+',choices=range(1,34),default=[2,7,30],metavar='N',
                        help='distinct 1-based indices in the fixed 33-sample selection')
    parser.add_argument('--official',action='store_true',help='run upstream moe-cache only')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    if len(set(args.cases)) != len(args.cases) or (not args.official and len(args.cases)!=3):
        parser.error('choose distinct samples, exactly three for the LES pilot')
    args.arm='official' if args.official else 'les'
    args.order=[(n,'M') for n in args.cases] if args.official else list(zip(args.cases,('ABC','BCA','CAB')))
    args.harness=ROOT/'les-harness23-1229'
    args.support=args.harness/'Comni/bench/les-m5-direct'
    args.data=ROOT/'lesspeeddata.FVXvzaQT'
    args.device='M5'
    args.ablation_stats=ablation_stats
    os.environ.update(NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
    sys.path[:0]=[str(args.support),str(args.build/args.arm/'src/tools/server/bench/speed-bench')]
    import run as bench
    import tiers
    import speed_bench as client
    import requests
    from run import check
    args.original=ROOT/'models'/bench.ORIGINAL
    args.packed=ROOT/'models'/bench.PACKED
    args.entry=tiers.plan(4096)
    sp.bench,sp.check,sp.client,sp.requests=bench,check,client,requests
    sp.REVS['les']=BASE
    sp.TREES['les']=TREE
    with (args.build/'active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
