"""Exercise graph boundaries with the packed Qwen4 model on the original prompts."""
import argparse
import re
import time
from pathlib import Path

import qwen4
from compare import check, dump, now, sha
from pr44_checks import PORT, env, guarded, init_control, setup, wait_info
from pr44_compat import measure


def run(args,folder,initial,case):
    target=PORT/(qwen4.MODEL+'-LES.gguf')
    prompt=PORT/'inputs'/f'case{case}.txt'
    digest,count=qwen4.PROMPTS[case]
    width=512 if case==3 else 1
    check(sha(prompt)==digest,'input')
    results=[]
    for i,(tag,mode) in enumerate([('port','single'),('barrier','single'),('port','sync')]):
        if i:
            time.sleep(30 if width==512 else 10)
        name=tag+'-'+mode
        scores=folder/(name+'.f32')
        binary=(PORT if tag=='port' else args.barrier)/'build/bin'
        cmd=env(binary)+['LLAMA_MOE_DECODE_WINDOW=80','LLAMA_MOE_LOG_EVERY_STEP=1']
        cmd+=list(map(str,[args.output/('les-ubatch-'+tag),mode,target,prompt,width,scores]))
        rec,log,raw=measure(args,folder,name,cmd,initial,[target])
        m=re.match(rb'mode=\w+ tokens=(\d+) width=(\d+) calls=(\d+) vocab=(\d+)',raw)
        calls=(count+width-1)//width if mode=='sync' else 1
        check(m and tuple(map(int,m.groups()[:3]))==(count,width,calls),'call dimensions')
        check(str(binary/'libllama.') in log and 'MTL0 (Apple M5)' in log and
              '40 layers bound decode tensors' in log and 'on cache=80' in log and
              'bypass (F_NOCACHE=1)' in log and 'offloaded 41/41' in log,'runtime')
        batches=[int(v) for v in re.findall(r'\[les\] (?:prefill|decode) #\d+ tok=(\d+) layers=',log)]
        check(batches==[min(width,count-i) for i in range(0,count,width)]+[1]*15,'batch sizes')
        n,t=wait_info(log,tag=='barrier')
        check(n==((count-1)//width if tag=='barrier' else 0),'barriers')
        ids=list(map(int,raw.splitlines()[1:]))
        check(len(ids)==16 and scores.stat().st_size==int(m[4])*16*4,'scores')
        results.append(dict(name=name,values=int(m[4])*16,logits=sha(scores),tokens=ids,calls=calls,barriers=n,
                            wait_us=t,peak=rec['peak'],batches=batches))
        print(now(),name,calls,n,t,results[-1]['logits'][:16],flush=True)
    dump(folder/'results.json',results)
    check(len({r['logits'] for r in results})==1 and all(r['tokens']==results[0]['tokens'] for r in results),
          'logits or tokens differ')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('barrier',type=Path)
    parser.add_argument('--cases',nargs='+',type=int,choices=[2,3],default=[2,3])
    args=parser.parse_args()
    setup(args)
    init_control(args)
    guarded(args,[(f'case{i}',30,run,(i,)) for i in args.cases])
