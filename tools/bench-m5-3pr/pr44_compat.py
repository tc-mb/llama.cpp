"""Check full-model context isolation and replay deterministic expert LoRA scores."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import qwen4
from compare import bench, check, dump, now, sha
from pr44_checks import HERE, PORT, BASE, env, guarded, setup
from pr44_control import pages

BIN = PORT/'build/bin'
SRC = PORT/'src'


def compile_context(dest):
    cmd=['/usr/bin/clang++','-std=c++17','-O2','-Wall','-Wextra','-Werror']
    cmd+=['-I'+str(SRC/p) for p in ['include','ggml/include','src']]
    cmd+=[str(HERE/'context.cpp'), '-L'+str(BIN), '-lllama','-lggml','-lggml-base',
          '-Wl,-rpath,'+str(BIN),'-o',str(dest/'context-check')]
    dump(dest/'context-build.json',cmd)
    subprocess.run(cmd,check=True)


def measure(args,folder,label,command,initial,files=()):
    before={}
    if files:
        for _ in range(3):
            pages(args.helper,'evict',files)
            before=pages(args.helper,'inspect',files)
            if bench.empty(before):
                break
            time.sleep(1)
        check(bench.empty(before),'cache still resident')
    libraries=next((s.split('=',1)[1].split(':')[0] for s in command if s.startswith('DYLD_LIBRARY_PATH=')),None)
    meta=dict(revision=getattr(args,'revision',BASE),library=sha(Path(libraries)/'libllama.dylib') if libraries else None,ready=before)
    result=bench.measure(folder,label,command,initial,meta,limit=8192)
    bench.guard(bench.memory(),initial)
    dump(folder/(label+'.json'),result)
    log=(folder/(label+'.log')).read_text(errors='replace')
    check(not re.search(r'F_NOCACHE .*failed|out of memory|fallback to shared bank|MTL0_Private',log,re.I),
          'unexpected fallback')
    return result,log,(folder/(label+'.out')).read_bytes()


def models(args,kind):
    if kind=='v47':
        return [args.models/bench.ORIGINAL], PORT.parent/'models'/bench.PACKED
    files=sorted(qwen4.FIRST.parent.glob('*.gguf'))
    check(len(files)==3 and files[0]==qwen4.FIRST, 'standard shards')
    return files,PORT/(qwen4.MODEL+'-LES.gguf')


def contexts(args,folder,initial,kind):
    _,packed=models(args,kind)
    prompts=[args.inputs/(key+'.txt') for key in ('t8','t7')]
    check(all(sha(p)==args.manifest['input'][p.name] for p in prompts),'input')
    fixture=folder/'adapter.gguf'
    cmd=env(BIN)+list(map(str,[args.output/'context-check',packed,*prompts,fixture]))
    rec,log,raw=measure(args,folder,'contexts',cmd,initial,[packed])
    out=raw.decode()
    print(out,flush=True)
    check('offloaded 41/41' in log and '40 layers bound decode tensors' in log and
          'bypass (F_NOCACHE=1)' in log and str(BIN/'libllama.') in log,'context backend')
    match=re.search(r'tokens=40 matched=40 checked=(\d+) max_delta_a=0 max_delta_b=0 after_free=4',out)
    check(match and int(match[1])==40*int(re.search(r'vocab=(\d+)',out)[1]), 'context isolation')
    check(all('adapter_phase='+p in out for p in ('prefill','decode')), 'inactive adapter')
    used=[int(n) for n in re.findall(r'pf_used=(\d+)',log)]
    check(any(used),'no prefetch hits')
    dump(folder/'results.json',dict(adapter=sha(fixture),count=int(match[1]),peak=rec['peak'],consumed=used))


def replay(args,folder,initial,kind):
    import numpy as np
    root=args.fixtures or args.output
    ctx,=[p for p in root.glob('ctx-'+kind+'.a*') if (p/'complete').exists()]
    fixture=ctx/'adapter.gguf'
    check(sha(fixture)==json.loads((ctx/'results.json').read_text())['adapter'],'adapter changed')
    original,packed=models(args,kind)
    traces={}
    for mode,files in [('plain',original),('les',[packed])]:
        if traces:
            time.sleep(10)
        scores=folder/(mode+'.f32')
        cmd=env(BIN)+list(map(str,[args.output/'context-check',files[0],args.inputs/'t8.txt',mode,fixture,scores]))
        rec,log,raw=measure(args,folder,mode,cmd,initial,files)
        check('offloaded 41/41' in log and 'MTL0 (Apple M5)' in log and str(BIN/'libllama.') in log,'replay backend')
        check(('40 layers bound decode tensors' in log)==(mode=='les'), 'wrong replay mode')
        rows=re.findall(rb'enable=(-?\d+) step=(\d+) token=(\d+) vocab=(\d+)',raw)
        check(len(rows)==24,'missing scores')
        data=np.fromfile(scores,dtype=np.float32).reshape(3,8,int(rows[0][3]))
        delta=[float(abs(data[1,0]-data[0,0]).max()),float(abs(data[2,1]-data[0,1]).max())]
        check(min(delta)>0 and np.array_equal(data[2,0],data[0,0]),'LoRA control')
        traces[mode]=(data, [int(row[2]) for row in rows],sha(scores))
        print(now(),kind,mode,'logits',data.size,'max_change',delta,'peak',rec['peak'],flush=True)
    x,y=traces['plain'],traces['les']
    diff=abs(x[0]-y[0])
    summary=dict(values=diff.size, different=int(np.count_nonzero(diff)), tokens_equal=x[1]==y[1],
                 bytes_equal=x[2]==y[2], max_by_step=diff.max(axis=2).tolist(), hashes=[x[2],y[2]])
    print(now(),kind,summary,flush=True)
    dump(folder/'results.json',summary)
    check(summary['tokens_equal'] and summary['bytes_equal'],'standard vs LES logits')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--fixtures',type=Path)
    parser.add_argument('--tasks',nargs='+',default=['ctx-v47','ctx-q4','lora-v47','lora-q4'])
    args=parser.parse_args()
    setup(args)
    compile_context(args.output)
    jobs=[]
    for name in args.tasks:
        task,kind=name.split('-')
        check(kind in ('q4','v47'),'model')
        jobs.append((name,15,{'ctx':contexts,'lora':replay}[task],(kind,)))
    guarded(args,jobs)
