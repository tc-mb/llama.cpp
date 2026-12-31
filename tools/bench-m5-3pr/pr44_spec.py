"""Speculative decoding probes. The four-layer slice and the extra head are fixtures."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from compare import ROOT, bench, check, dump, now, sha
from pr44_checks import env, guarded, setup
from pr44_compat import BIN, SRC, measure

SLICE = ROOT/'lesuplain.sVLK89TP/plain-slice.gguf'
PROMPT = 'The capital of France is'


def make_mtp(path):
    import numpy as np
    sys.path.insert(0,str(SRC/'gguf-py'))
    from gguf import GGUFReader, GGUFWriter, GGUFValueType
    source=GGUFReader(SLICE)
    arch='qwen35moe'
    check(not path.exists() and source.fields['general.architecture'].contents()==arch,'source')
    check(source.fields[arch+'.block_count'].contents()==4 and
          source.fields[arch+'.expert_count'].contents()==16,'slice')
    n=source.fields[arch+'.embedding_length'].contents()
    out=GGUFWriter(path,arch)
    flags=arch+'.attention.recurrent_layers'
    check(source.fields[flags].contents()==[True,True,True,False],'layers')
    changes={arch+'.block_count':5, flags:[True,True,True,False,False], 'general.name':'Qwen35MoE small synthetic MTP'}
    for k,v in source.fields.items():
        if k.startswith('GGUF.') or k=='general.architecture':
            continue
        out.add_key_value(k,changes.get(k,v.contents()),v.types[0],
                          v.types[-1] if v.types[0]==GGUFValueType.ARRAY else None)
    out.add_uint32(arch+'.nextn_predict_layers',1)
    for t in source.tensors:
        out.add_tensor(t.name,t.data,raw_dtype=t.tensor_type,tensor_endianess=source.endianess)
        if t.name.startswith('blk.3.'):
            out.add_tensor('blk.4.'+t.name[6:],t.data,raw_dtype=t.tensor_type,tensor_endianess=source.endianess)
    # Copy the full-attention block and mix token / hidden inputs with a fixed linear map.
    eye=np.eye(n,dtype=np.float16)
    out.add_tensor('blk.4.nextn.eh_proj.weight',np.concatenate((eye*.5,eye*.5),axis=1).astype(np.float16))
    for name in ['enorm','hnorm']:
        out.add_tensor('blk.4.nextn.'+name+'.weight',np.ones(n,dtype=np.float32))
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()


def prepare(args,folder,initial):
    conv=str(SRC/'tools/moe/convert_les_gguf.py')
    py=[sys.executable,'-B']
    measure(args,folder,'fixture',py+[str(Path(__file__).resolve()),'--make',str(folder/'mtp.gguf')],initial)
    for name,source in [('trunk',SLICE),('mtp',folder/'mtp.gguf')]:
        dst=folder/(name+'-les.gguf')
        measure(args,folder,name+'-pack',py+[conv,'pack','--model',str(source),'--out',str(dst)],initial)
        _,_,result=measure(args,folder,name+'-verify',py+[conv,'verify','--model',str(source),'--packed',str(dst)],initial)
        check(b'byte-identical' in result,'GGUF verification')
        print(now(),name,result.decode()[-155:],flush=True)
    dump(folder/'fixtures.json',{p.name:sha(p) for p in folder.glob('*.gguf')})


def run(args,folder,initial,case,binary=BIN,extra_env=()):
    f,=[x for x in (args.fixtures or args.output).glob('prepare.a*') if (x/'complete').exists()]
    tree=case=='tree'
    mtp=case.startswith('mtp')
    full=case=='target'
    les=case!='mtp-plain'
    if full:
        target=args.models/bench.PACKED
    elif mtp:
        target=f/('mtp-les.gguf' if les else 'mtp.gguf')
    else:
        target=f/'trunk-les.gguf'
    exe='llama-speculative' if tree else 'llama-speculative-simple'
    spec='draft-mtp' if mtp else 'draft-simple'
    flags=['-p',PROMPT,'--temp','0','-s','42','--ignore-eos','--color','off','-ngl','99','--fit','off',
           '-nr','-c','512','-b','128','-ub','128','-t','4','-tb','4']
    flags+=['-lv','5']
    bank=['--moe-slot-bank',('256' if full else '16'),'--moe-decode-window','12','--moe-prefill-resident','8']
    cmd=env(binary)+[*extra_env,str(binary/exe),'-m',str(target),*flags,'-n','15','--spec-type',spec,
                  '--spec-draft-n-max','2','--spec-draft-n-min','1','--spec-draft-p-min','0']
    if not mtp:
        cmd+=['-md',str(SLICE),'-ngld','99']
    if les:
        cmd+=bank
    rec,log,out=measure(args,folder,case,cmd,initial,[target])
    check('MTL0 (Apple M5)' in log and str(binary/'libllama.') in log,'backend')
    check(('pack_layers=' in log)==les,'LES status')
    if mtp:
        check('creating MTP draft context against the target model' in log and 'loading draft model' not in log,'sharing')
    elif not tree:
        check("loading draft model '" + str(SLICE) in log, 'separate draft')
    def counter(label):
        return int(re.findall(r'\b'+label+r'\s*=\s*(\d+)',log)[-1])
    predicted=counter('n_predict')
    accepted=counter('n_accept')
    drafted=counter('n_drafted')
    totals=re.findall(r'#gen tokens\s*=\s*(\d+)',log)
    gen=max(map(int,totals)) if totals else drafted
    check(predicted>=16 and gen>0,'did not generate drafts')
    if case=='matched':
        check(accepted>0,'no accepted drafts for identical weights')
    time.sleep(10)
    # Same greedy target without speculation. The MTP fixture uses the unmodified four-layer trunk.
    ref=(args.models/bench.PACKED) if full else SLICE
    reference=env(binary)+[str(binary/'llama-completion'),'-m',str(ref),*flags,'-n',str(predicted),
                        '--no-conversation','--no-display-prompt']
    if full:
        reference+=bank
    _,_,plain=measure(args,folder,'reference',reference,initial,[ref])
    check(PROMPT.encode() in out, 'prompt not printed')
    generated=out.split(PROMPT.encode(),1)[1].rstrip(b'\n')
    expected=plain.rstrip(b'\n')
    result=dict(case=case,shared=mtp,generated=gen,drafted=drafted,accepted=accepted,n_predict=predicted,
                matches_greedy=bool(expected) and generated==expected,peak=rec['peak'])
    dump(folder/'results.json',result)
    print(now(),result,flush=True)
    check(result['matches_greedy'],'output changed')


if __name__=='__main__':
    if sys.argv[1]=='--make':
        make_mtp(Path(sys.argv[2]))
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument('output',type=Path)
        parser.add_argument('--fixtures',type=Path)
        parser.add_argument('--tasks',nargs='+',choices=['prepare','matched','target','tree','mtp-plain','mtp-les'],
                            default=['prepare','matched','target','mtp-plain','mtp-les','tree'])
        args=parser.parse_args()
        setup(args)
        test=args.output/'param-check'
        cmd=['/usr/bin/clang++','-std=c++17','-Wall','-Wextra','-Werror']
        for d in ['common','include','src','ggml/include','vendor']:
            cmd += ['-isystem',str(SRC/d)]
        cmd+=[str(Path(__file__).with_name('pr44_params.cpp')),'-L'+str(BIN),'-lllama-common','-lllama','-lggml',
              '-lggml-base','-Wl,-rpath,'+str(BIN),'-o',str(test)]
        dump(args.output/'param-build.json',cmd)
        subprocess.run(cmd,check=True)
        with (args.output/'params.out').open('x') as log:
            subprocess.run([str(test)],check=True,stdout=log)
        jobs=[(name,10,prepare,()) if name=='prepare' else (name,10,run,(name,)) for name in args.tasks]
        guarded(args,jobs)
