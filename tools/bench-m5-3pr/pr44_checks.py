"""M5 PR 44 verification on immutable builds. All inference goes through the pressure guard."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

import compare
import qwen4
import ubatch
from after_hadamard import REFERENCES
from compare import ROOT, SUPPORT, MANIFEST, ENTRY, bench, check, dump, now, read, sha, start
from pr44_sync import BASE
from pr44_control import CANDIDATE

HERE = Path(__file__).resolve().parent
PORT = ROOT/'qwen4-pr44.flFvIPrg'
WINDOWS = 'LLAMA_MOE_LAYER_WINDOWS='+','.join(f'{i}:{w}' for i,w in enumerate(ENTRY['widths']))


def setup(args, **metadata):
    check(Path.cwd() == ROOT/'mc3-bench' and args.output.resolve().parent == ROOT, 'directory')
    check(BASE == CANDIDATE == qwen4.validate(PORT), 'source')
    args.models, args.inputs = ROOT/'models', ROOT/'les-inputs-20261228'
    args.files = bench.file_ids(args)
    args.helper = args.output/'cache-pages'
    args.calibrations = 0
    check(sha(args.inputs/'manifest.json') == MANIFEST, 'input manifest')
    args.manifest = json.loads((args.inputs/'manifest.json').read_text())
    subprocess.run(['cc','-O2','-Wall','-Werror',str(SUPPORT/'cache-pages.c'),'-o',str(args.helper)],check=True)
    dump(args.output/'metadata.json',dict(runner=read('git','rev-parse','HEAD'), product=getattr(args,'revision',BASE),
                                        files=args.files, time=now(), **metadata))


def env(binary):
    return [f'DYLD_LIBRARY_PATH={binary}:{Path.home()}/.local/libomp/lib','DYLD_PRINT_LIBRARIES=1',
            'GGML_METAL_SHARED_BUFFERS_ENABLE=1', 'LLAMA_MOE_F_NOCACHE=1',
            'LLAMA_MOE_IO_PRIORITY=1','LLAMA_MOE_ADAPT_READ=1','LLAMA_MOE_RETAIN_REUSE=1']


def wait_info(log, forced):
    events = set(re.findall(r'les_barriers=(\d+) wait_us=(\d+)', log))
    check(len(events) == int(forced), 'barrier log '+str(events))
    return tuple(map(int,events.pop())) if events else (0,0)


def init_control(args):
    check((args.barrier/'exit-code').read_text().strip()=='0' and
          (args.barrier/'revision').read_text().strip()==BASE, 'missing control')
    for name, path in [('port',PORT), ('barrier',args.barrier)]:
        cache = (path/'build/CMakeCache.txt').read_text().splitlines()
        for line in ('GGML_OPENMP_ENABLED:INTERNAL=ON','CMAKE_BUILD_TYPE:STRING=Release',
                     'GGML_METAL:BOOL=ON','GGML_METAL_EMBED_LIBRARY:BOOL=ON'):
            check(line in cache, line)
        ubatch.VERSIONS[name]=path
        ubatch.BUILDS[path]=(path/'src', BASE, None)
        ubatch.build(args.output,name,path)


def correctness(args,folder,initial,case,width):
    scores=[]
    for i,(tag,mode) in enumerate([('port','single'),('barrier','single'),('port','sync')]):
        if i:
            time.sleep(30 if case=='long_4k' else 10)
        label=tag+'-'+mode
        rec=ubatch.run_one(args,folder,tag,mode,case,width,initial,None)
        check(rec['widths_verified'] and any(rec['used']), 'ubatches or prefetch')
        log=(folder/(label+'.log')).read_text(errors='replace')
        count,wait=wait_info(log,tag=='barrier')
        rec.update(barriers=count,wait_us=wait,version=tag,mode=mode)
        if tag=='barrier':
            check(count==(rec['tokens']-1)//width,'barrier count '+str(count))
        scores.append(rec)
        print(now(),case,label,'barriers',count,'wait_us',wait,flush=True)
    same=len({v['logits_sha'] for v in scores})==1
    expected=REFERENCES[case][1]
    dump(folder/'results.json',dict(items=scores,same=same,reference=expected))
    check(same and scores[0]['logits_sha']==expected, 'logits differ, see results')
    print(now(),case,'three-way exact logits match',flush=True)


def speed(args,folder,initial,r):
    records=[]
    for pos,tag in enumerate(('port','barrier') if r%2==0 else ('barrier','port')):
        if pos:
            time.sleep(30)
        b=(PORT if tag=='port' else args.barrier)/'build/bin'
        cmd=env(b)+[WINDOWS,str(b/'llama-completion'),'-m',str(args.models/bench.PACKED),
                    '-f',str(args.inputs/'long_4k.txt'),'-no-cnv','-n','128','--ignore-eos','--temp','0','-s','42',
                    '--fit','off','-c','8192','-b','4608','-ub','512','-t','4','-tb','4','-ngl','99',
                    '--perf','-lv','5','-nr','--moe-slot-bank','256','--moe-decode-window','39','--moe-prefill-resident','32']
        meta=dict(version=tag,round=r,revision=BASE,library=sha(b/'libllama.dylib'),
                  cold=bench.prepare_cache(args,folder,tag,True,initial))
        rec=bench.measure(folder,tag,cmd,initial,meta)
        bench.guard(bench.memory(),initial)
        log=(folder/(tag+'.log')).read_text(errors='replace')
        check(str(b/'libllama.') in log, 'library')
        check(rec['sha']==args.manifest['expected']['long_4k'],'reference output')
        rec.update(compare.validate(log,'les','long_4k',True))
        compare.check_suite(log,rec,'les','long_4k',BASE)
        n,t=wait_info(log,tag=='barrier')
        rec.update(version=tag,round=r,barriers=n,wait_us=t)
        dump(folder/(tag+'.json'),rec)
        print(now(),tag, 'pp={pp:.3f} tg={tg:.3f} barriers={barriers} wait_us={wait_us}'.format(**rec),flush=True)
        if tag=='barrier':
            check(n>=8,'expected a split prompt')
        records.append(rec)
    check((folder/'port.out').read_bytes()==(folder/'barrier.out').read_bytes(), 'output changed')
    dump(folder/'results.json',records)


def guarded(args, jobs):
    initial=start(args)
    for index,(label,delay,action,params) in enumerate(jobs):
        if index:
            time.sleep(delay)
        for attempt in range(1,4):
            folder=args.output/f'{label}.a{attempt}'
            folder.mkdir()
            print(now(),folder.name,flush=True)
            try:
                action(args,folder,initial,*params)
                bench.guard(bench.memory(),initial)
                (folder/'complete').write_text(now()+'\n')
                break
            except bench.MemoryStop as exc:
                (folder/'pressure').write_text(str(exc))
                print(now(),str(exc),flush=True)
                if attempt==3:
                    raise
                time.sleep(60)
                initial=start(args)
    print(now(),'COMPLETE',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('barrier',type=Path)
    parser.add_argument('--tasks',nargs='+',default=['t8','long_4k','speed'],choices=['t8','long_4k','speed'])
    args=parser.parse_args()
    setup(args)
    init_control(args)
    jobs=[]
    for case in args.tasks:
        if case=='speed':
            jobs.extend((f'speed.r{i}',60 if i==0 else 30,speed,(i,)) for i in range(3))
        else:
            jobs.append((case,30,correctness,(case,1 if case=='t8' else 512)))
    guarded(args,jobs)
