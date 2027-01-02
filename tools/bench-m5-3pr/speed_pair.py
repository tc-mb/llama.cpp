"""Paired, single-slot SPEED-Bench qualitative measurements on the two Apple hosts."""
import argparse
import fcntl
import json
import os
import re
import plistlib
from statistics import median
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

from speed_data import SOURCES, digest, load_samples

REVS = {'official': '2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5', 'les': '36cd23759952e3b2aa20ffb1068fcc378d72efb9'}
TREES = {'official': '57c761972ea58a3ee2615279b35c7c562191e121', 'les': '30d61a513b66c60eff1720c882728fa83054b04a'}
SUMS = {
    'M5': {'official': 'cae2f5a59d20e707827284977e7b2b7d561bb8e0c1175c0686167bc1f79e06e0',
           'les': 'd96599853d07f882c8a0cb3eb0634922988fad0c6c09f8a08ff29191f7b3ae5c'},
    'M6': {'official': '5e7f73da4199118d01263d93cd8103c31d19e81be270e8a82ca8c52877ba0c23',
           'les': '245376df1628102c62d44719731dac2256d4e49676b9e1332ec1d3c22e85ee61'},
}
MODELS = {'official':'9ecf91e814d7e9adc64325b1b65f8628a9b1bb8da4f61a92869ca7489bfd888e',
          'les':'6eccf1164f72df2f0cc57fc5e794d5c459baeecac7dd6cbcda12637800d65598'}
CLIENT = 'adc36d81afa810672e8c70727381bcb7cfc00975b47908c860a000695dc1d111'
SELECTION = 'efc387ca6b640e9d74f4f5eff12da0d2635d7441f0134b6cf4b1cd8905798d8c'
EXTRA = dict(temperature=0, seed=42, cache_prompt=False)
OSL = 512
SUPPORT = 'fbd90035596f5a6443a227466c0f2c8f10130f2c'


class Models(dict):
    def __truediv__(self, key):
        return self[key]


def log(*items):
    print(bench.now(), *items, flush=True)


def put(path, value):
    with path.open('x') as out:
        json.dump(value, out, indent=2, ensure_ascii=False)
        out.write('\n')


def wait_until(t, why):
    seconds = max(0, t-time.time())
    if seconds > 0:
        log('cooling', why, round(seconds,1), 'seconds', 'until', time.strftime('%F %T',time.localtime(t)))
        time.sleep(seconds)


def verify(args):
    read,sha = bench.read,bench.sha
    check(read('sysctl','-n','machdep.cpu.brand_string') == 'Apple '+args.device, 'CPU')
    check(int(read('sysctl','-n','hw.memsize')) == (32 if args.device=='M5' else 16)*2**30, 'memory')
    if args.device == 'M5':
        check('AC Power' in read('pmset','-g','batt'), 'AC required')
    check(read('git','-C',str(args.harness),'rev-parse','HEAD') == SUPPORT, 'harness')
    check(not read('git','-C',str(args.harness),'status','--porcelain'), 'dirty harness')
    repo = Path(__file__).resolve().parents[2]
    check(not read('git','-C',str(repo),'status','--porcelain'), 'dirty runner')
    check((args.build/'exit-code').read_text().strip() == '0', 'build failed')
    programs = {}
    for arm,rev in REVS.items():
        d = args.build/arm
        check((d/'revision').read_text().strip()==rev and (d/'tree').read_text().strip()==TREES[arm], 'revision')
        check(sha(d/'binaries.sha256') == SUMS[args.device][arm], 'build digest')
        programs[arm] = {Path(f).name:h for h,f in (s.split() for s in (d/'binaries.sha256').read_text().splitlines())}
        if args.device == 'M5':
            programs[arm]['libllama-server-impl.dylib'] = {
                'official':'5924ccd32fa1fa5f4186e6d42c871de792cf167c2b8c212a78b27823dbe793bd',
                'les':'30cce448473a91b10e53a35ac8ef192fc4bac8f7b148dd612c9aee15110110e6'}[arm]
        check(all(sha(d/'build/bin'/k)==h for k,h in programs[arm].items()), 'binary drift '+arm)
        config = (d/'build/CMakeCache.txt').read_text().splitlines()
        for flag in ('CMAKE_BUILD_TYPE:STRING=Release','GGML_METAL:BOOL=ON','GGML_METAL_EMBED_LIBRARY:BOOL=ON',
                     'GGML_OPENMP_ENABLED:INTERNAL=ON','LLAMA_BUILD_SERVER:BOOL=ON'):
            check(flag in config,flag)
    check(sha(Path(client.__file__)) == CLIENT, 'unexpected SPEED-Bench client')
    files = {'official':args.original,'les':args.packed}
    args.models = Models({bench.ORIGINAL:args.original,bench.PACKED:args.packed})
    args.files = bench.file_ids(args)
    checks = [s.split(maxsplit=1) for s in (args.output/'models.sha256').read_text().splitlines()]
    stamps = (args.output/'identity').read_text().splitlines()
    for pos,(arm,path) in enumerate(files.items()):
        st = path.lstat()
        check(not path.is_symlink() and path.name in args.files, 'model path')
        check(checks[pos] == [MODELS[arm],str(path)], 'model digest')
        check(stamps[pos] == f'{st.st_dev} {st.st_ino} {st.st_size} {int(st.st_mtime)}','model changed')
    check(bench.idle(),'model in use')
    args.helper=args.output/'cache-pages'
    if not args.helper.exists():
        subprocess.run(['/usr/bin/cc','-O2','-Wall','-Wextra','-Werror',str(args.support/'cache-pages.c'),
                        '-o',str(args.helper)],check=True)
    args.calibrations = len(list(args.output.glob('probe-*')))
    groups,index,skips = load_samples(args.data,client)
    check(digest(index)==SELECTION and sum(x['turns'] for x in index)==53, 'sample selection')
    order = [[s.category,s.id,list(REVS)[::1 if i%2==0 else -1]] for i,s in
             enumerate(s for g in groups.values() for s in g)]
    meta = dict(device=args.device, build=str(args.build), files=args.files, revs=REVS, trees=TREES,
                manifests=programs, support=SUPPORT, client=CLIENT, selection=SELECTION, sources=SOURCES,
                order=order, inputs=index, skipped=skips, settings=EXTRA, osl=OSL, budget=args.entry)
    path=args.output/'metadata.json'
    if path.exists():
        check(json.loads(path.read_text())==meta,'resume mismatch')
    else:
        put(path,meta)
    with (args.output/'invocations.jsonl').open('a') as out:
        print(json.dumps(dict(time=bench.now(),argv=sys.argv,revision=read('git','-C',str(repo),'rev-parse','HEAD'))),file=out)
    log('verified',args.device,'samples',len(index),'turns',sum(x['turns'] for x in index),skips)
    return order,{s.id:s for g in groups.values() for s in g}


def command(args,folder,arm,port):
    bindir = args.build/arm/'build/bin'
    env = [f'DYLD_LIBRARY_PATH={bindir}:{Path.home()}/.local/libomp/lib','DYLD_PRINT_LIBRARIES=1',
           'GGML_METAL_SHARED_BUFFERS_ENABLE=1']
    if arm == 'les':
        env += ['LLAMA_MOE_F_NOCACHE=1','LLAMA_MOE_IO_PRIORITY=1','LLAMA_MOE_ADAPT_READ=1',
                'LLAMA_MOE_RETAIN_REUSE=1','LLAMA_MOE_LAYER_WINDOWS='+','.join(f'{i}:{w}' for i,w in enumerate(args.entry['widths']))]
        flags = ['--moe-slot-bank',str(args.entry.get('bank',256)),
                 '--moe-decode-window',str(min(args.entry['widths'])),'--moe-prefill-resident','32']
        if hasattr(args, 'read_cap'):
            env.append('LLAMA_MOE_PREFETCH_READ='+str(args.read_cap))
        if getattr(args, 'decode_mode', None):
            env.append('LLAMA_MOE_DECODE_ABLATION='+args.decode_mode)
    else:
        env += ['LLAMA_MOE_CACHE_DIRECT_IO=1']
        flags = ['-cmoe','-lm','mmap','--moe-cache-mib','4096','--moe-cache-cpu-share','0','--moe-cache-host-mib','0']
    model = args.packed if arm=='les' else args.original
    return ['/usr/bin/time','-l','-o',str(folder/'time'),'/usr/bin/env']+env+[
            str(bindir/'llama-server'),'-m',str(model),'--host','127.0.0.1','--port',str(port),
            '--no-ui','-np','1','-c','8192','-fa','on','-b','512','-ub','512','-t','4','-tb','4','-ngl','99',
            '-nr','--fit','off','--cache-ram','0','--no-context-shift','--jinja','--perf','-lv','4']+flags


def request(sample,url,folder):
    original=client.run_request
    turns=[]
    def measured(endpoint,model,messages,osl,extra_inputs,timeout):
        inp = digest(messages)
        data,elapsed = original(endpoint,model,messages,osl,extra_inputs,timeout)
        msg = data['choices'][0]['message']
        timings,usage = data['timings'],data['usage']
        check(usage['prompt_tokens_details']['cached_tokens']==0 and not timings.get('cache_n',0), 'KV cached')
        check(0 < usage['completion_tokens'] <= OSL and timings['prompt_n'] > 0, 'invalid counts')
        check(not timings.get('draft_n',0), 'speculation')
        record = dict(input=inp, output=digest(msg),content=digest(msg.get('content')), elapsed=elapsed,
                      timings=timings,usage=usage,finish=data['choices'][0]['finish_reason'])
        turns.append(record)
        put(folder/f'turn-{len(turns)}.json',record)
        put(folder/f'message-{len(turns)}.json',msg)
        log('turn',len(turns),sample.id,usage['completion_tokens'],'tg',timings.get('predicted_per_second'))
        return data,elapsed
    client.run_request=measured
    try:
        result=client.run_one(sample,url+'/v1/chat/completions',None,OSL,EXTRA,600)
    finally:
        client.run_request=original
    put(folder/'client.json',asdict(result))
    check(result.ok and len(turns)==len(sample.turns),result.error or 'missing turns')
    return asdict(result),turns

def drive():
    raw = subprocess.check_output(['/usr/sbin/ioreg','-a','-r','-c','IOBlockStorageDriver','-d','2'],
                                  env=bench.CLEAN,timeout=5)
    disk, = [r['Statistics'] for r in plistlib.loads(raw)
             if any('APPLE SSD' in c.get('IORegistryEntryName','') for c in r.get('IORegistryEntryChildren',[]))]
    return dict(time=time.monotonic(), bytes=disk['Bytes (Read)'],ops=disk['Operations (Read)'],
                ticks=disk['Total Time (Read)'], errors=disk['Errors (Read)'])


def check_drive(samples,arm,output):
    # Flag sustained changes in both latency and throughput, never discard a slow result.
    rates,latencies=[],[]
    for a,b in zip(samples,samples[1:]):
        size=b['bytes']-a['bytes']
        ops=b['ops']-a['ops']
        if size>=128*2**20 and ops>=100:
            rates.append(size/2**30/(b['time']-a['time']))
            latencies.append((b['ticks']-a['ticks'])/ops/1000)
    check(samples[0]['errors']==samples[-1]['errors'],'device error')
    if not rates:
        return {'slow':False,'n':0}
    rate,lat=median(rates),median(latencies)
    others=[]
    for mark in output.glob('*/complete.json'):
        old=json.loads((mark.parent/arm/'result.json').read_text())['drive']
        if old['n']>=8:
            others.append(old)
    slow=False
    if len(others)>=3 and len(rates)>=8:
        slow = rate < .70*median(x['gib_s'] for x in others) and lat > 1.75*median(x['us'] for x in others)
    return dict(slow=slow,n=len(rates),gib_s=rate,us=lat)


def check_log(args,folder,arm):
    text = (folder/'server.log').read_text(errors='replace')
    root=str(args.build/arm/'build/bin')
    layers = len(args.entry['widths'])
    gpu = args.entry.get('gpu',41)
    for marker in ('MTL0 (Apple '+args.device+')', f'offloaded {gpu}/{gpu}', 'libomp.dylib',root+'/libllama.',
                   root+'/libggml-metal.',root+'/libggml-cpu.', root+'/libllama-server-impl.'):
        check(marker in text, 'missing '+marker)
    check(not re.search('F_NOCACHE .*failed|failed to set F_NOCACHE|direct I/O read failed|no direct I/O for|'
                        'disabled after a failed read|out of memory|MoE host cache size =|MTL0_Private|'
                        'MoE cache budget is too small|failed to decode|direct I/O is not used',text,re.I),'fallback')
    for k,v in [('n_ctx',8192),('n_batch',512),('n_ubatch',512)]:
        check(re.search(r'\b'+k+r'\s*=\s*'+str(v)+r'\b',text), k)
    if arm=='official':
        slots = args.entry.get('slots',2252)
        mib = float(re.search(r'MoE cache size =\s*([\d.]+) MiB',text)[1])
        check(abs(mib-args.entry['official'])<0.01,'official cache capacity')
        for s in ('direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)','8 threads, 32 pinned slots of 2 MiB',
                  f'populated {slots}/{slots} MoE cache slots','0% of the misses on the CPU'):
            check(s in text,'cache '+s)
        amounts=re.findall(r'llama_moe_cache: direct I/O: ([\d.]+) MiB read',text)
        info=re.findall(r'ubatch <= 8: hits = (\d+), misses = (\d+) \(0 on the CPU\), hit rate = ([\d.]+)%',text)
        check(amounts and float(amounts[-1])>0 and info, 'incomplete cache counters')
        a,b,h=info[-1]
        return dict(mib=mib,hits=int(a),misses=int(b),hit_pct=float(h),read_mib=float(amounts[-1]))
    bank = args.entry.get('bank',256)
    planned = getattr(args,'multi',False) or getattr(args,'decode_mode',None)
    budget_marker = f"{args.entry['les']:.2f} MiB " + ('planned' if planned else 'resident')
    cap = getattr(args, 'read_cap', 8)
    if hasattr(args, 'read_cap'):
        check('prefill_prefetch=on' in text and f'lookahead-split: read={cap} predict=1' in text, 'prefill')
    for s in ('bypass (F_NOCACHE=1)',f'pack_layers={layers}/{layers} bank={bank}','preadv=on',budget_marker,
              f'lookahead-prefetch: on depth=8 read={cap} window=on',f'{layers} layers bound decode tensors','per-layer widths on'):
        check(s in text,'LES '+s)
    info=re.findall(r'lookahead-prefetch: armed=[^\n]+',text)
    total=re.findall(r'total\[final\]: miss=(\d+) bytes=([\d.]+) MiB pread=(\d+)ms',text)
    if getattr(args, 'decode_mode', None):
        return args.ablation_stats(args, text, info, total)
    check(info and total,'incomplete LES statistics')
    counters={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',info[-1])}
    check(counters['published']>=counters['pf_used']>0,'no prefetch consumption')
    return dict(mib=round(args.entry['les'],2),read_mib=float(total[-1][1]),**counters)


def stop_server(proc):
    if proc.poll() is not None:
        return
    # The process group belongs only to this launch. Ask the server to flush its counters.
    try:
        children = subprocess.run(['/usr/bin/pgrep','-P',str(proc.pid)],text=True,capture_output=True)
        for pid in children.stdout.split():
            if os.getpgid(int(pid)) == proc.pid:
                os.kill(int(pid),signal.SIGINT)
        proc.wait(timeout=15)
    except (ProcessLookupError,subprocess.TimeoutExpired):
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()


def launch(args,folder,arm,sample,initial):
    folder.mkdir()
    check(bench.idle(),'competing model')
    if args.device == 'M5':
        check('AC Power' in bench.read('pmset','-g','batt'),'lost AC')
    cache=bench.prepare_cache(args,folder,arm,True,initial)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    cmd=command(args,folder,arm,port)
    put(folder/'command.json',dict(cmd=cmd,arm=arm,revision=REVS[arm],input=sample.id,cache=cache,at=bench.now()))
    before=bench.memory()
    bench.guard(before,initial)
    samples=[before]
    drives=[drive()]
    stop=threading.Event()
    failed=[]
    url=f'http://127.0.0.1:{port}'
    log('start',folder.parent.name,arm)
    with (folder/'server.log').open('xb') as out:
        io_start=bench.device_reads()
        start=time.monotonic()
        proc=subprocess.Popen(cmd,env=bench.CLEAN,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        def guard():
            try:
                while not stop.wait(0.5):
                    m=bench.memory()
                    samples.append(m)
                    drives.append(drive())
                    bench.guard(m,initial)
            except Exception as e:
                failed.append(e)
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
        monitor=threading.Thread(target=guard,daemon=True)
        monitor.start()
        try:
            while True:
                check(proc.poll() is None,'server exited before health')
                check(time.monotonic()-start < 180, 'health timeout')
                try:
                    with requests.get(url+'/health',timeout=2) as reply:
                        if reply.status_code == 200 and reply.json().get('status')=='ok':
                            break
                except requests.RequestException:
                    pass
                time.sleep(0.2)
            ready=time.monotonic()
            result,turns=request(sample,url,folder)
            done=time.monotonic()
        finally:
            try:
                stop_server(proc)
            finally:
                stop.set()
                monitor.join()
                samples.append(bench.memory())
                put(folder/'memory.json',samples)
                drives.append(drive())
                put(folder/'drive.json',drives)
                if failed:
                    raise failed[0]
                bench.guard(samples[-1],initial)
    io_end=bench.device_reads()
    check(proc.returncode==0, f'server exit {proc.returncode}')
    perf=(folder/'time').read_text()
    peak,rss=[int(re.search(r'(\d+)\s+'+s,perf)[1])/2**20 for s in ('peak memory footprint','maximum resident set size')]
    if peak>getattr(args,'peak_limit',8192) or int(re.search(r'(\d+)\s+swaps\b',perf)[1]):
        raise bench.MemoryStop(f'process memory limit or swap, footprint {peak:.1f}')
    stats=check_log(args,folder,arm)
    post=bench.cache_action(args,'inspect')
    bench.guard(bench.memory(),initial)
    output=dict(arm=arm,sample=sample.id,category=sample.category,rev=REVS[arm],startup_s=ready-start,
                request_s=done-ready,peak_mib=peak,rss_mib=rss,io_start=io_start,io_end=io_end,
                ssd_mib=(io_end['bytes']-io_start['bytes'])/2**20,cache=stats,post=post,
                pressure=len(samples),drive=check_drive(drives,arm,args.output),result=result,turns=turns,end=time.time())
    put(folder/'result.json',output)
    log('finish',folder.parent.name,arm,'pp/tg',result['prompt_per_second'],result['predicted_per_second'],
        'peak',round(peak,1),'rss',round(rss,1))
    return output


def compare_results(a,b):
    check(a['sample']==b['sample'] and len(a['turns'])==len(b['turns']),'sample mismatch')
    check(abs(a['cache']['mib']-b['cache']['mib'])<1.02,'budget mismatch')
    check(a['turns'][0]['input']==b['turns'][0]['input'],'initial input mismatch')
    return [dict(input=x['input']==y['input'],output=x['output']==y['output'],
                 content=x['content']==y['content'],finish=x['finish']==y['finish'])
            for x,y in zip(a['turns'],b['turns'])]


def run(args, verify_run=verify):
    order,samples=verify_run(args)
    if args.check_only:
        return
    due=int((args.output/'verified').read_text())+600
    initial=tiers.start(args)
    for i,(cat,sid,arms) in enumerate(order):
        completed=list(args.output.glob(f'{i:02d}.{cat}.*/complete.json'))
        if completed:
            check(len(completed)==1,'duplicate trial')
            due=json.loads(completed[0].read_text())['due']
            continue
        previous=list(args.output.glob(f'{i:02d}.{cat}.a*'))
        if previous:
            due=max(due,max(d.stat().st_mtime for d in previous)+60)
        for j in range(3):
            folder=args.output/f'{i:02d}.{cat}.a{len(previous)+j+1}'
            try:
                wait_until(due,'before '+folder.name)
                folder.mkdir()
                m=bench.memory()
                bench.guard(m,initial)
                a=launch(args,folder/arms[0],arms[0],samples[sid],initial)
                wait_until(a['end']+60+(900 if a['drive']['slow'] else 0),'between versions')
                b=launch(args,folder/arms[1],arms[1],samples[sid],initial)
                same=compare_results(a,b)
                delay=600 if i+1<len(order) and order[i+1][0]!=cat else 60
                if i+1==len(order):
                    delay=0
                due=b['end']+delay+(900 if b['drive']['slow'] and delay else 0)
                put(folder/'complete.json',dict(sample=sid,order=arms,comparison=same,due=due))
                if hasattr(args,'report'):
                    args.report(args)
                log('COMPLETE',i+1,'/',len(order),cat,'same outputs',sum(t['output'] for t in same),'/',len(same))
                break
            except bench.MemoryStop as exc:
                folder.mkdir(exist_ok=True)
                put(folder/'pressure.json',dict(time=bench.now(),message=str(exc)))
                log('pressure',exc)
                if j==2:
                    raise
                time.sleep(60)
                initial=tiers.start(args)
            except Exception as exc:
                folder.mkdir(exist_ok=True)
                put(folder/'error.json',dict(time=bench.now(),message=str(exc)))
                raise
    log('FINISHED',args.device)


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=('M5','M6'),required=True)
    for key in ('output','harness','build','data','source','original','packed'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    args.support=args.harness/'Comni/bench/les-m5-direct'
    sys.path[:0]=[str(args.support),str(args.source/'tools/server/bench/speed-bench')]
    os.environ.update(NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
    import run as bench
    import tiers
    import requests
    import speed_bench as client
    check=bench.check
    args.entry=tiers.plan(4096)
    with (args.build/'active.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
