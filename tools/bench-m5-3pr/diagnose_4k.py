"""Short M5 4K crossover with equal numbers of first and second starts per binary."""
import argparse
import concurrent.futures
import ctypes as ct
import fcntl
from pathlib import Path
import threading
import time

from matched import BUILD, ROOT, bench, check, dump, now, run_one, setup, start


def sample_thermal(stop):
    # Public NSProcessInfo thermal state, on the same monotonic clock as sample_drive.
    foundation = ct.CDLL('/System/Library/Frameworks/Foundation.framework/Foundation')
    objc = ct.CDLL('/usr/lib/libobjc.A.dylib')
    lookup = ct.CFUNCTYPE(ct.c_void_p, ct.c_char_p)
    sel = lookup(('sel_registerName', objc))
    invoke = ct.CFUNCTYPE(ct.c_void_p, ct.c_void_p, ct.c_void_p)(('objc_msgSend', objc))
    integer = ct.CFUNCTYPE(ct.c_long, ct.c_void_p, ct.c_void_p)(('objc_msgSend', objc))
    info = invoke(lookup(('objc_getClass', objc))(b'NSProcessInfo'), sel(b'processInfo'))
    check(foundation and info, 'missing process info')
    state = sel(b'thermalState')
    samples = []
    while True:
        samples.append((time.monotonic_ns(), integer(info, state)))
        if stop.wait(0.25):
            return samples


def run(output):
    candidate = argparse.Namespace(
        build=ROOT/'lesreviewbuild.5IyJU745',
        revision='04a610901515e6c2482195c14e0edd81633ab557',
        digest='4f3965f7fa6d1def8d49a886adb149e41bacc8e395cf4839608ac1a19c2ccada')
    labels = {'A': 'les', 'B': 'les-updated'}
    order = [('long_4k', r, [labels[c] for c in pair])
             for r, pair in enumerate(('AB', 'AA', 'BB', 'AB', 'BA'))]
    args = setup(output, order, candidate)
    args.trace_4k = True
    initial = start(args)
    for case, r, pair in order:
        for attempt in range(1, 4):
            folder = output/f'r{r}.a{attempt}'
            folder.mkdir()
            print(now(), folder.name, pair, flush=True)
            try:
                results = []
                for i, arm in enumerate(pair):
                    if r or i:
                        time.sleep(30)
                    launch = folder/str(i)
                    launch.mkdir()
                    result = run_one(args, launch, case, r, arm, initial)
                    results.append((result['mib'], (launch/(arm+'.out')).read_bytes()))
                check(results[0] == results[1], 'budget or output mismatch')
                (folder/'complete').write_text(now()+'\n')
                break
            except bench.MemoryStop as exc:
                (folder/'pressure').write_text(str(exc)+'\n')
                if attempt == 3:
                    raise
                time.sleep(60)
                initial = start(args)
    print(now(), 'COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    target = parser.parse_args().output
    with (BUILD/'active.lock').open('a') as lock, concurrent.futures.ThreadPoolExecutor(1) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stop = threading.Event()
        thermal = pool.submit(sample_thermal, stop)
        try:
            run(target)
        finally:
            stop.set()
            dump(target/'thermal.json', thermal.result())
