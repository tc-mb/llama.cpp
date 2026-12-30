"""Run matched Metal builds on the three local vision cases, one process at a time."""
import argparse
import fcntl
import json
import re
import subprocess
import threading
import time
from pathlib import Path

from compare import ROOT, SUPPORT, OLD, ENTRY, REVISIONS, UNIFIED, bench, check, read, sha, now, dump, start, validate_cache

ASSETS = ROOT/'les-vision-4096'
PROJECTOR = 'mmproj-model-f16.gguf'
CASES = {
    'd1': ('d1_scenery_mountain_lake.jpg', 'd_describe.txt', 582),
    'd2': ('d2_animal_cat_closeup.jpg', 'd_describe.txt', 592),
    'table': ('a3_table_ada_parking.png', 'table_ada_md.txt', 661),
}
ARMS = ('official', 'combined', 'les')
ORDERS = ((0,1,2), (2,1,0), (1,2,0), (0,2,1), (2,0,1), (1,0,2))
PAIR = ('les', 'les-updated')
BINARIES = ('llama-mtmd-cli','libllama.dylib','libggml-cpu.dylib','libggml-metal.dylib','libmtmd.dylib')
INPUTS = {
    'd1_scenery_mountain_lake.jpg': 'd5f356d82eacaf01407c6c33df0bad7096398e8fe901fc0a6287144ca311ba20',
    'd2_animal_cat_closeup.jpg': 'e342cc8286ce5f7057437639fe1b46425796db311ca010300ecc221e165a356b',
    'a3_table_ada_parking.png': '46ecee6bdb568dc45576f1fb4242cd779ff1f1aba0ff024594237599d2cb7eff',
    'd_describe.txt': '718694d8a25cd7e14b392608bad94c1cc9ab6cd2a083f4121c10085e2cf6d48c',
    'table_ada_md.txt': 'd392ed9cfa2bd10a409413078f2710935b5232d28d1c9ca24f8c55d9ab3f9d33',
    PROJECTOR: 'bff3b688e14c300eca273092c37c50a0ddfcc2054e079af1a0480edeed5d20f1',
}


def digest(f):
    return read('/usr/bin/shasum', '-a', '256', str(f)).split()[0]


def blocks():
    for i, case in enumerate(CASES):
        for r in range(6):
            order = tuple(ARMS[(j+i)%3] for j in ORDERS[r])
            yield case, r, order


def pairs(rounds):
    for i, case in enumerate(CASES):
        for r in range(rounds+1):
            yield case, r, PAIR[::-1] if (i+r)%2 else PAIR


def validate(log, arm, case, standard_les=False):
    for marker in ('MTL0 (Apple M5)', 'offloaded 41/41', 'n_threads = 4',
                   str(Path.home()/'.local/libomp/lib/libomp.dylib'), 'has vision encoder',
                   'using MTL0 backend', 'chat template example:'):
        check(marker in log, 'missing ' + marker)
    for key, val in [('n_ctx',4096),('n_batch',512),('n_ubatch',512)]:
        check(re.search(r'\b'+key+r'\s*=\s*'+str(val)+r'\b',log), key)
    check(not re.search(r'failed to (?:load|encode|decode)|using CPU backend|context shift|context full',log,re.I),
          'vision path error')
    enc = re.findall(r'mtmd batch encoding done in (\d+) ms',log)
    parts = re.findall(r'decoding image batch (\d+)/(\d+), n_tokens_batch = (\d+)',log)
    img_ms = re.findall(r'image decoded \(batch \d+/\d+\) in (\d+) ms',log)
    check(len(enc)==1 and int(enc[0])>0 and len(parts)==len(img_ms)==2, 'image timing')
    check(parts==[('1','2','512'),('2','2',str(CASES[case][2]-512))], 'image tokens')
    check(re.findall(r'image decoded \(batch (\d+/\d+)\)',log)==['1/2','2/2'], 'image batch order')
    times = re.findall(r'llama_perf_context_print:\s+(?:prompt )?eval time\s*=\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs)',log)
    check(len(times)==2, 'missing P/D')
    (p,n),(d,k)=times
    p,d,n,k=float(p),float(d),int(n),int(k)
    check(n>CASES[case][2] and n+128<4096 and k in (127,128), 'unexpected P/D counts')
    result=validate_cache(log,arm,standard_les=standard_les)
    result.update(tokens=n, steps=k, pp=n*1000/p, tg=k*1000/d, prefill_ms=p, decode_ms=d,
                  image_tokens=CASES[case][2], encode_ms=int(enc[0]), image_batches_ms=sum(map(int,img_ms)),
                  image_batch_ms=list(map(int,img_ms)),
                  load_ms=float(re.search(r'llama_perf_context_print:\s+load time\s*=\s*([\d.]+) ms',log)[1]))
    return result


def launch(args,folder,case,r,arm,initial,standard_les=False):
    root=(args.vision_builds[arm] if hasattr(args, 'vision_builds') else args.build/arm)/'build/bin'
    exe=root/'llama-mtmd-cli'
    img,txt,_=CASES[case]
    model=args.models/(bench.PACKED if (arm in PAIR and not standard_les) or arm == 'packed' else bench.ORIGINAL)
    for f in [img,txt]:
        check(sha(ASSETS/f)==args.assets[f], 'changed input')
    proj=ASSETS/PROJECTOR
    check(proj.stat().st_mtime_ns==args.proj_stamp, 'changed projector')
    env=[f'DYLD_LIBRARY_PATH={root}:{Path.home()}/.local/libomp/lib','DYLD_PRINT_LIBRARIES=1',
         'GGML_METAL_SHARED_BUFFERS_ENABLE=1']
    if arm in PAIR:
        env += ['LLAMA_MOE_F_NOCACHE=1','LLAMA_MOE_IO_PRIORITY=1','LLAMA_MOE_ADAPT_READ=1',
                'LLAMA_MOE_RETAIN_REUSE=1','LLAMA_MOE_LAYER_WINDOWS='+','.join(f'{i}:{w}' for i,w in enumerate(ENTRY['widths']))]
        flags=['--moe-slot-bank','256','--moe-decode-window','39','--moe-prefill-resident','32']
    else:
        env+=['LLAMA_MOE_CACHE_DIRECT_IO=1']
        flags=['-cmoe','-lm','mmap','--moe-cache-mib','4096','--moe-cache-cpu-share','0','--moe-cache-host-mib','0']
    prompt=(ASSETS/txt).read_text().rstrip('\n')
    cmd=env+[str(exe),'-m',str(model),'--mmproj',str(proj),'--image',str(ASSETS/img),'-p',prompt,
             '-n','128','--ignore-eos','--temp','0','-s','42','--fit','off','-b','512','-ub','512',
             '-t','4','-tb','4','-ngl','99','--perf','-lv',str(getattr(args, 'verbosity', 4)),'-c','4096','-nr']+flags
    meta=dict(arm=arm, case=case, round=r, revision=args.revisions[arm], plan=ENTRY, assets=args.assets,
              binaries={k:sha(root/k) for k in BINARIES})
    if args.refactor:
        check(meta['binaries']==args.binaries[arm], 'changed vision binaries '+arm)
    meta['cache']=bench.prepare_cache(args,folder,arm,True,initial)
    visible=[]
    stop=threading.Event()
    def watch():
        out=folder/(arm+'.out')
        while not stop.wait(0.01):
            if out.exists() and out.stat().st_size:
                visible.append(time.monotonic())
                break
    thread=threading.Thread(target=watch,daemon=True)
    thread.start()
    begin=time.monotonic()
    try:
        record=bench.measure(folder,arm,cmd,initial,meta,limit=8192)
    finally:
        stop.set()
        thread.join()
    record['post_cache']=bench.cache_action(args,'inspect')
    bench.guard(bench.memory(),initial)
    check(visible and (folder/(arm+'.out')).stat().st_size>0,'empty stdout')
    record['first_output_s']=visible[0]-begin
    log=(folder/(arm+'.log')).read_text(errors='replace')
    for f in ('llama-mtmd-cli','libllama.','libggml-metal.','libggml-cpu.','libmtmd.'):
        check(str(root/f) in log, 'unexpected binary '+f)
    record.update(validate(log,'combined' if arm == 'packed' else arm,case,standard_les))
    perf=(folder/(arm+'.time')).read_text()
    if args.refactor:
        check(record['published']>=record['pf_used']>0 and record['les_read_mib']>0, 'LES activity')
        check(0<record['first_output_s']<record['wall'], 'invalid first output timing')
        check(int(re.search(r'(\d+)\s+swaps\b',perf)[1])==0, 'process swapped')
    record.update(case=case, arm=arm, round=r, revision=args.revisions[arm], budget=4096,
                  rss=int(re.search(r'(\d+)\s+maximum resident set size',perf)[1])/2**20)
    dump(folder/(arm+'.json'),record)
    print(now(),folder.name,arm,'pp=%.2f tg=%.2f peak=%.1f rss=%.1f encode=%d tokens=%d steps=%d' %
          tuple(record[k] for k in ('pp','tg','peak','rss','encode_ms','tokens','steps')),record['sha'][:16],flush=True)
    return record


def run(args):
    args.calibrations=0
    initial=start(args)
    refs={}
    schedule=pairs(args.rounds) if args.refactor else blocks()
    for i,(case,r,order) in enumerate(schedule):
        for attempt in (1,2,3):
            folder=args.output/f'{i:03d}.{case}.r{r}.4096.a{attempt}'
            folder.mkdir()
            print(now(),folder.name,order,flush=True)
            try:
                results=[launch(args,folder,case,r,arm,initial) for arm in order]
                ids={(v['sha'],v['tokens'],v['steps'],v['image_tokens'],
                      (folder/(v['arm']+'.out')).read_bytes()) for v in results}
                check(len(ids)==1,'inconsistent outputs or token counts '+case)
                identity=next(iter(ids))
                check(refs.setdefault(case,identity)==identity,'drift across rounds '+case)
                check(max(v['mib'] for v in results)-min(v['mib'] for v in results)<1.02,'capacity mismatch')
            except bench.MemoryStop as exc:
                (folder/'pressure').write_text(str(exc)+'\n')
                print(now(),folder.name,exc,flush=True)
                if attempt==3:
                    raise
                time.sleep(60)
                initial=start(args)
                continue
            except Exception as exc:
                (folder/'error').write_text(str(exc)+'\n')
                raise
            (folder/'complete').write_text(now()+'\n')
            break


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path)
    p.add_argument('legacy_text_build',type=Path,nargs='?',metavar='text_build')
    p.add_argument('legacy_text_run',type=Path,nargs='?',metavar='text_run')
    p.add_argument('output',type=Path)
    p.add_argument('--text-build', type=Path)
    p.add_argument('--text-run', type=Path)
    p.add_argument('--refactor-base', metavar='COMMIT')
    p.add_argument('--refactor', metavar='COMMIT')
    p.add_argument('--rounds', type=int, choices=(2,4), help='measured pairs per image after one warmup pair (default 2)')
    args=p.parse_args()
    if args.legacy_text_build or args.legacy_text_run:
        check(not args.text_build and not args.text_run, 'do not mix positional and named text paths')
        args.text_build,args.text_run=args.legacy_text_build,args.legacy_text_run
    check(args.text_build and args.text_run, 'expected both text build and text run')
    if args.refactor is not None:
        check(args.refactor_base==UNIFIED and re.fullmatch('[0-9a-f]{40}',args.refactor) and
              args.refactor!=UNIFIED, 'expected c36fe0ebf baseline and distinct full commit IDs')
        args.rounds=args.rounds or 2
        args.revisions={'les':UNIFIED, 'les-updated':args.refactor}
    else:
        check(args.refactor_base is None and args.rounds is None, '--refactor-base and --rounds require --refactor')
        args.revisions={a:REVISIONS[a] for a in ARMS}
    return args


def check_text_pair(args, text):
    check(text['revisions']==args.revisions and text['updated_build']==str(args.text_build), 'different text comparison')
    check(text['support']==OLD and text['budget']==ENTRY and text['openmp'] is True, 'text settings')
    d=args.text_build/'les'
    check((d/'revision').read_text().strip()==args.refactor, 'text build revision')
    for name,expected in [('original','9ecf91e814d7e9adc64325b1b65f8628a9b1bb8da4f61a92869ca7489bfd888e'),
                          ('packed','6eccf1164f72df2f0cc57fc5e794d5c459baeecac7dd6cbcda12637800d65598')]:
        check((d/(name+'.sha256')).read_text().split()[0]==expected, name+' checksum')


def check_pair_build(args, arm, d, repo, config, commands):
    check(read('git','-C',str(repo),'rev-parse','--abbrev-ref','HEAD')=='HEAD', 'expected detached HEAD')
    tree=read('git','-C',str(repo),'rev-parse','HEAD^{tree}')
    check((d/'tree').read_text().strip()==tree, 'tree mismatch '+arm)
    if arm=='les-updated':
        check(read('git','-C',str(repo),'merge-base',UNIFIED,'HEAD')==UNIFIED, 'wrong refactor ancestor')
        check((args.text_build/'les/tree').read_text().strip()==tree, 'text build tree')
    check('CMAKE_HOME_DIRECTORY:INTERNAL='+str(repo) in config.splitlines() and
          'GGML_OPENMP:BOOL=ON' in config.splitlines(), 'wrong build source or OpenMP')
    files={entry['file'] for entry in json.loads(commands)}
    for src in ('src/llama-moe-cache.cpp','src/llama-moe-slot.cpp','tools/mtmd/mtmd-cli.cpp'):
        check(str(repo/src) in files, 'missing compile entry '+src)
    manifest={Path(file).name:h for h,file in
              (line.split(maxsplit=1) for line in (d/'binaries.sha256').read_text().splitlines())}
    args.binaries[arm]={name:manifest[name] for name in BINARIES}


def main():
    args=parse_args()
    args.models=ROOT/'models'
    check(Path.cwd()==ROOT/'mc3-bench' and not read('git','status','--porcelain'),'driver checkout')
    check(read('sysctl','-n','machdep.cpu.brand_string')=='Apple M5','wrong CPU')
    check(read('sysctl','-n','hw.memsize')=='34359738368','wrong memory')
    for folder in (args.build,args.text_build,args.text_run):
        check((folder/'exit-code').read_text().strip()=='0','incomplete predecessor')
    args.files=bench.file_ids(args)
    text=json.loads((args.text_run/'metadata.json').read_text())
    check(text['files']==args.files,'model file change')
    check('OK: 653 byte-identical' in (args.text_build/'les/verify.log').read_text(),'model verification')
    if args.refactor:
        check_text_pair(args,text)
    assets=[PROJECTOR]+sorted({file for img,txt,_ in CASES.values() for file in (img,txt)})
    check(all((ASSETS/f).is_file() and not (ASSETS/f).is_symlink() for f in assets),'missing vision input')
    args.assets={f:digest(ASSETS/f) for f in assets}
    args.proj_stamp=(ASSETS/PROJECTOR).stat().st_mtime_ns
    check(args.assets[PROJECTOR]==INPUTS[PROJECTOR],'projector checksum')
    if args.refactor:
        check(args.assets==INPUTS, 'vision assets changed')
    args.binaries={}
    for arm,revision in args.revisions.items():
        d=args.build/arm
        repo=d/'src' if args.refactor else ROOT/('mc3-'+arm)
        check((d/'revision').read_text().strip()==revision==read('git','-C',str(repo),'rev-parse','HEAD'),'revision '+arm)
        check(not read('git','-C',str(repo),'status','--porcelain'),'dirty runtime checkout')
        subprocess.run(['shasum','-a','256','-c','binaries.sha256'],cwd=d,check=True)
        config=(d/'build/CMakeCache.txt').read_text()
        for flag in ('CMAKE_BUILD_TYPE:STRING=Release','GGML_OPENMP_ENABLED:INTERNAL=ON','GGML_METAL:BOOL=ON',
                     'GGML_METAL_EMBED_LIBRARY:BOOL=ON','LLAMA_BUILD_MTMD:BOOL=ON'):
            check(flag in config,'configure '+flag)
        commands=(d/'build/compile_commands.json').read_text()
        check('GGML_USE_OPENMP' in commands and 'libomp.dylib' in (d/'cpu-link.log').read_text(),'OpenMP')
        check('-fcoverage-mapping' not in commands,'diagnostic build')
        if args.refactor:
            check_pair_build(args,arm,d,repo,config,commands)
    with (args.text_build/'active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.refactor:
            check(subprocess.run(['pgrep','-x','context-check']).returncode==1, 'context check running')
        args.helper=args.output/'cache-pages'
        check(not args.helper.exists() and not (args.output/'metadata.json').exists(),'new directory required')
        subprocess.run(['/usr/bin/cc','-O2','-Wall','-Wextra','-Werror',str(SUPPORT/'cache-pages.c'),
                        '-o',str(args.helper)],env=bench.CLEAN,check=True)
        dump(args.output/'metadata.json',dict(build=str(args.build),assets=args.assets,files=args.files,
             revisions=args.revisions,cases=CASES,budget=ENTRY,harness=read('git','rev-parse','HEAD'),
             text_build=str(args.text_build),text_run=str(args.text_run),rounds=args.rounds or 5,
             support=OLD,os=read('sw_vers','-productVersion'),openmp=True,time=now()))
        run(args)
        print(now(),'COMPLETE',flush=True)


if __name__=='__main__':
    main()
