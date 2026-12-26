"""Record full-run counters and guard samples, retaining partial runs separately."""
import csv
import hashlib
import json
import re
from pathlib import Path

dst = Path(__file__).resolve().parent
build = dst.parents[2] / 'build-les2'
runs = build / 'runs'
rows = []
hashes = {}


def file_hash(path):
    if path not in hashes:
        hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes[path]


for manifest in sorted(runs.glob('*/commands.jsonl')):
    root = manifest.parent
    for cmd in map(json.loads, manifest.read_text().splitlines()):
        name = cmd['name']

        def path(ext):
            return root / (name + '.' + ext)

        if not path('mem').exists():
            continue
        samples = json.loads(path('mem').read_text())
        info = json.loads(path('json').read_text()) if path('json').exists() else {}
        log = path('log').read_text()
        loaded = re.search(r'build-les2/([a-z0-9_-]+)/libllama\.', log)
        out = hashlib.sha256(path('out').read_bytes()).hexdigest()
        ok = info and out == cmd['expected'] == info['sha256']
        phase = name.startswith('phases.')
        if phase:
            expected = hashlib.sha256((root / 'phases.base.out').read_bytes()).hexdigest()
            ok = len(path('out').read_text().splitlines()) == 512 and out == expected
            if ok:
                perf = path('time').read_text()
                info.update(peak_mib=int(re.search(r'(\d+)\s+peak memory footprint', perf)[1]) / 2**20,
                            real_s=float(re.search(r'([\d.]+)\s+real', perf)[1]))
        result = dict(series=root.name, run=name, started=samples[0]['time'], status='ok' if ok else 'incomplete',
                      pp=info.get('pp'), tg=info.get('tg'), tokens=info.get('n_tokens'),
                      steps=info.get('n_decode'), wall_s=info.get('real_s'), peak_mib=info.get('peak_mib'),
                      output_sha256=out, library=loaded[1] if loaded else '', lib_sha256=cmd['lib'],
                      input_sha256=' '.join(cmd['input']), exe_sha256=cmd['exe'], metal_sha256=cmd.get('metal'),
                      samples=len(samples), pressure=max(x['pressure'] for x in samples),
                      swap_increase=max(x['swap'] for x in samples) - samples[0]['swap'],
                      swapouts=samples[-1]['Swapouts'] - samples[0]['Swapouts'],
                      pageouts=samples[-1]['Pageouts'] - samples[0]['Pageouts'])
        warmup = re.search(r'^(\d+)\.(\d+)\.(\d+)\.(\d+).*?warming up the model', log, re.MULTILINE)
        result['before_warmup_s'] = None
        if warmup:
            minutes, seconds, ms, us = map(int, warmup.groups())
            result['before_warmup_s'] = minutes * 60 + seconds + ms / 1e3 + us / 1e6
        for key in ['read_mib', 'published', 'pf_used', 'miss_pred', 'miss_unpred', 'wait_hit', 'wait_to', 'stale', 'skipped']:
            result[key] = info.get(key)
        for key in ['hits', 'loads', 'trimmed', 'far_jobs', 'far_items', 'reuse_pending', 'cold_insert', 'next_norm', 'no_cont']:
            match = re.search(r'\[les\] (?:decode-bank-l0|screen|study):[^\n]*?\b' + key + r'=(\d+)', log)
            result[key] = match[1] if match else ''
        de = {int(i): float(v) for i, v in re.findall(r'\[les\] decode #(\d+) .*?pmgmt=([.\d]+)ms', log)}
        result['process_ms_step32_96'] = (de[96] - de[32]) / 64 if 96 in de and 32 in de else None
        if ok:
            assert loaded and result['pressure'] == 1 and result['swap_increase'] == result['swapouts'] == 0
            assert result['peak_mib'] <= 8192 and result['pageouts'] < 4096
            assert file_hash(build / loaded[1] / 'libllama.dylib') == cmd['lib']
            if 'metal' in cmd:
                assert file_hash(build / loaded[1] / 'libggml-metal.dylib') == cmd['metal']
            exe = build / 'phases' if phase else build / loaded[1] / 'llama-completion'
            assert file_hash(exe) == cmd['exe']
        rows.append(result)
with (dst / 'runs.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
for series in sorted(set(r['series'] for r in rows)):
    x = [r for r in rows if r['series'] == series]
    print(series, 'completed', sum(r['status'] == 'ok' for r in x), '/', len(x), 'peak',
          round(max((r['peak_mib'] or 0) for r in x), 1), 'samples', sum(r['samples'] for r in x))
