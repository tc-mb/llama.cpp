"""Check the active layer set of each LES context on the same packaged MTP fixture."""
import argparse
import json
from pathlib import Path
import re

import compare
import pr44_spec
import qwen4
from compare import ROOT, check, dump, now, read, sha
from pr44_checks import BASE, PORT, env, guarded, setup
from pr44_compat import measure
from pr44_control import QWEN_HASH


def spec(args,folder,initial,kind):
    case='target' if kind=='target' else 'mtp-plain' if kind=='plain' else 'mtp-les'
    extra=['LLAMA_MOE_LOG_EVERY_STEP=1']
    if kind=='widths':
        extra.append('LLAMA_MOE_LAYER_WINDOWS=0:9,1:10,2:11,3:12,4:15')
    if kind=='bank':
        extra.append('LLAMA_MOE_DECODE_WINDOW=0')
    pr44_spec.run(args,folder,initial,case,args.bin,extra)
    old=args.fixtures/(case+'.a1')
    out=case+'.out'
    check((folder/out).read_bytes()==(old/out).read_bytes(),'previous stdout')
    info=json.loads((folder/'results.json').read_text())
    ref=json.loads((old/'results.json').read_text())
    check(all(info[k]==ref[k] for k in ['generated','accepted','n_predict']),'acceptance')
    if case!='mtp-les':
        return
    log=(folder/(case+'.log')).read_text()
    banks=re.findall(r'init_windows: MoE slot bank \d+ groups, ([\d.]+) MiB planned; (\d+) projection views',log)
    phases=re.findall(r'\[les\] (prefill|decode) #(\d+) tok=(\d+) layers=(\d+)',log)
    check([int(n) for _,n in banks]==[12,3], 'unexpected projection views '+str(banks))
    counts={}
    for phase,i,n,layers in phases:
        check(layers in ('1','4') and int(n)>0 and (int(n)==1)==(phase=='decode'),'phase or active layer count')
        key=layers+'-'+phase
        counts[key]=counts.get(key,0)+1
        check(int(i)==counts[key], 'nonsequential counter '+str((key,i,counts[key])))
    # This greedy trace verifies two or three tokens per target pass. Only the head drafts one at a time.
    check(counts=={'1-decode':28,'1-prefill':16,'4-prefill':16},'batch counts '+str(counts))
    trunk=[n for _,_,n,k in phases if k=='4']
    head=[n for _,_,n,k in phases if k=='1' and n!='1']
    check(trunk==head and trunk[:2]==['2','4'] and sum(map(int,trunk[2:]))==info['generated']+14,
          'warmup, prompt or draft verification sizes')
    widths=re.findall(r'first MoE layers ([\d: ]+)\)',log)
    expected={'split':[[12,12,12,12],[12]],'widths':[[9,10,11,12],[15]],'bank':[]}[kind]
    check([[int(v) for v in re.findall(r':(\d+)',s)] for s in widths]==expected,'layer index '+str(widths))
    totals=[0,0] if kind=='bank' else list(map(sum,expected))
    for (mib,_),width in zip(banks,totals):
        check(abs(float(mib)-(16+width)*2039808/2**20)<.006,'allocation')
    report=dict(plans=banks,widths=widths,phases=counts,peak=info['peak'],output=sha(folder/out))
    dump(folder/'layer-check.json',report)
    print(now(),kind,report,flush=True)


def normal(args,folder,initial,arm):
    if arm=='single':
        path=args.fixtures/'prepare.a1'/'trunk-les.gguf'
        cmd=env(args.bin)+['LLAMA_MOE_LOG_EVERY_STEP=1',str(args.bin/'llama-completion'),'-m',str(path),
                          '-p',pr44_spec.PROMPT,'-n','16','--temp','0','--ignore-eos','-s','42','-nr','-lv','5',
                          '-c','512','-b','128','-ub','128','-t','4','-tb','4','-ngl','99','--fit','off',
                          '--no-conversation','--no-display-prompt','--moe-slot-bank','16','--moe-decode-window','12',
                          '--moe-prefill-resident','8']
        rec,log,out=measure(args,folder,arm,cmd,initial,[path])
        check(out==(args.fixtures/'mtp-les.a1'/'reference.out').read_bytes(),'greedy target output')
        rows=re.findall(r'\[les\] decode #(\d+) tok=1 layers=4',log)
        check(list(map(int,rows))==list(range(1,16)),'single token target steps '+str(rows))
        print(now(),'four-layer target decode',len(rows),'steps, matched',flush=True)
        return
    if arm=='qwen':
        cmd=[s.replace(str(PORT/'build/bin'),str(args.bin)) for s in qwen4.command(PORT,2,'direct')]
        cmd.insert(0,'DYLD_PRINT_LIBRARIES=1')
        model=Path(cmd[cmd.index('-m')+1])
        rec,log,_=measure(args,folder,'direct',cmd,initial,[model])
        check(rec['sha']==QWEN_HASH and str(args.bin/'libllama.') in log,'Qwen4 output or library')
        rec.update(qwen4.metrics(folder,2,'direct'))
        dump(folder/'qwen.json',rec)
        print(now(),arm,'original Qwen4 output matched, prefetched slots used',rec['pf_used'],flush=True)
        return
    args.coverage=args.cache_test=args.les_cache_test=args.les_update=args.p0_control=args.trace_4k=False
    args.verbosity=5
    args.openmp=args.suite=True
    args.pair={arm:args.revision}
    compare.launch(args,folder,'t8',1,arm,initial,bin_dir=args.bin)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('build',type=Path)
    p.add_argument('revision')
    p.add_argument('fixtures',type=Path)
    p.add_argument('--tasks',nargs='+',default=['split','widths','bank','single','plain','target','qwen','les','official'])
    args=p.parse_args()
    args.bin=args.build/'build/bin'
    src=args.build/'src'
    check(read('git','-C',str(src),'rev-parse','HEAD')==args.revision and
          not read('git','-C',str(src),'status','--porcelain'),'checkout')
    check((args.build/'exit-code').read_text().strip()=='0','build')
    lines=(args.build/'build/CMakeCache.txt').read_text().splitlines()
    for value in ['GGML_OPENMP_ENABLED:INTERNAL=ON','GGML_METAL:BOOL=ON','CMAKE_BUILD_TYPE:STRING=Release',
                  'CMAKE_HOME_DIRECTORY:INTERNAL='+str(src)]:
        check(value in lines,value)
    check((args.fixtures/'exit-code').read_text().strip()=='0','fixture run')
    fixture=args.fixtures/'prepare.a1'
    for name,value in json.loads((fixture/'fixtures.json').read_text()).items():
        check(sha(fixture/name)==value,'fixture changed')
    setup(args,reference=BASE,build=str(args.build),fixtures=str(args.fixtures))
    jobs=[]
    for mode in args.tasks:
        real=mode in ('qwen','les','official')
        jobs.append((mode,30 if real else 10,normal if real or mode=='single' else spec,(mode,)))
    guarded(args,jobs)
