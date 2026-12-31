"""M5 ordinary inference check on a local four-layer slice. No cache performance claims."""
import argparse
import fcntl
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from compare import BASELINES, CONTEXT, MANIFEST, ROOT, bench, check, dump, now, read, sha


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def slice_model(source, target, fold_down=0):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'gguf-py'))
    from gguf import GGUFReader, GGUFWriter, GGUFValueType

    model = GGUFReader(source)
    arch = 'qwen35moe'
    check(model.fields['general.architecture'].contents() == arch and
          model.fields[arch+'.block_count'].contents() == 40 and
          model.fields[arch+'.expert_count'].contents() == 256 and
          model.fields[arch+'.expert_used_count'].contents() == 8, 'unexpected source')
    check(not target.exists(), 'use a new output directory')
    writer = GGUFWriter(target, arch)
    recurrent = arch+'.attention.recurrent_layers'
    check(model.fields[recurrent].contents()[:4] == [True, True, True, False], 'attention layout')
    overrides = {arch+'.block_count': 4, arch+'.expert_count': 16,
                 recurrent: [True, True, True, False], 'general.name': 'Qwen35MoE local test slice'}
    for key, field in model.fields.items():
        if key.startswith('GGUF.') or key in ('general.architecture', 'general.size_label'):
            continue
        kind = field.types[0]
        subtype = field.types[-1] if kind == GGUFValueType.ARRAY else None
        writer.add_key_value(key, overrides.get(key, field.contents()), kind, sub_type=subtype)

    folded = set()
    if fold_down:
        import numpy as np
        from gguf import GGMLQuantizationType, dequantize
        folded = {f'blk.{i}.ffn_down_exps.weight' for i in range(fold_down)}
        writer.add_prism_hadamard_version(1)
        writer.add_prism_hadamard_transform('normalized-sylvester-walsh-hadamard')
        writer.add_prism_hadamard_block_size(64)
        writer.add_prism_hadamard_axis('input-last-dimension')
        writer.add_prism_hadamard_sign_mode('identity')
        writer.add_prism_hadamard_weight_names(sorted(folded))
        h = np.ones((1, 1), dtype=np.float32)
        while len(h) < 64:
            h = np.block([[h, h], [h, -h]])
        h /= 8
        check(np.array_equal(np.einsum('ij,jk->ik',h,h), np.eye(64)), 'rotation')

    # The outer NumPy axis indexes experts for both the router and the three projections.
    reduced = 0
    size = 0
    for tensor in model.tensors:
        block = re.match(r'blk\.(\d+)\.', tensor.name)
        if block and int(block[1]) >= 4:
            continue
        data = tensor.data
        if re.fullmatch(r'blk\.\d+\.ffn_(gate_inp|(?:gate|up|down)_exps)\.weight', tensor.name):
            check(data.shape[0] == 256, 'expert axis '+tensor.name)
            data = data[:16]
            reduced += 1
        dtype = tensor.tensor_type
        if tensor.name in folded:
            w = dequantize(data, dtype)
            check(w.shape[-1] % 64 == 0, 'fold width')
            blocks = w.reshape(-1, 64)
            data = np.einsum('ij,jk->ik',blocks,h).astype(np.float16).reshape(w.shape)
            recovered = np.einsum('ij,jk->ik',data.reshape(-1, 64).astype(np.float32),h)
            error = np.linalg.norm(recovered - blocks) / np.linalg.norm(w)
            check(error < 0.001, 'fold residual')
            print(tensor.name, 'relative residual', error)
            dtype = GGMLQuantizationType.F16
            folded.remove(tensor.name)
        size += data.nbytes
        writer.add_tensor(tensor.name, data, raw_dtype=dtype, tensor_endianess=model.endianess)
    check(not folded, 'missing folded experts')
    check(reduced == 16 and size < 2 << 30, 'unexpected slice dimensions')
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print('4 layers, 16 experts, top 8, bytes', target.stat().st_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('build', type=Path, help='candidate build root')
    parser.add_argument('output', type=Path)
    parser.add_argument('--refactor', required=True)
    parser.add_argument('--refactor-base', choices=BASELINES, default=CONTEXT)
    parser.add_argument('--prepare', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    repo = ROOT/'les-stable23-1229'
    directory, binaries = BASELINES[args.refactor_base]
    base = ROOT/directory
    source = ROOT/'models'/bench.ORIGINAL
    model = args.output/'plain-slice.gguf'
    prompt = ROOT/'les-inputs-20261228/t8.txt'
    check(Path.cwd() == ROOT/'mc3-bench' and not read('git', 'status', '--porcelain'), 'benchmark checkout')
    check(read('sysctl', '-n', 'machdep.cpu.brand_string') == 'Apple M5' and
          read('sysctl', '-n', 'hw.memsize') == '34359738368', 'wrong machine')
    if args.prepare:
        check(digest(source) == '9ecf91e814d7e9adc64325b1b65f8628a9b1bb8da4f61a92869ca7489bfd888e', 'source SHA')
        slice_model(source, model)
        return
    check(args.refactor != args.refactor_base and args.refactor == read('git', '-C', str(repo), 'rev-parse', 'HEAD') and
          read('git', '-C', str(repo), 'merge-base', args.refactor_base, 'HEAD') == args.refactor_base and
          not read('git', '-C', str(repo), 'status', '--porcelain'), 'runtime checkout')
    manifest = prompt.parent/'manifest.json'
    check(sha(manifest) == MANIFEST and sha(prompt) == json.loads(manifest.read_text())['input'][prompt.name], 'prompt')
    check(sha(base/'les/binaries.sha256') == binaries, 'baseline binaries')
    builds = [('plain', base, args.refactor_base), ('plain-updated', args.build, args.refactor)]
    with (base/'active.lock').open('a') as left, (args.build/'active.lock').open('a') as right:
        for lock in (left, right):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(subprocess.run(['pgrep', '-x', 'context-check']).returncode == 1, 'context check running')
        for _, root, rev in builds:
            d = root/'les'
            check((root/'exit-code').read_text().strip() == '0' and (d/'revision').read_text().strip() == rev and
                  (d/'tree').read_text().strip() == read('git', '-C', str(repo), 'rev-parse', rev+'^{tree}'), 'build')
            subprocess.run(['shasum', '-a', '256', '-c', 'binaries.sha256'], cwd=d, check=True)
        initial = bench.stable()
        prep = [sys.executable, '-B', *sys.argv, '--prepare']
        results = {'prepare': bench.measure(args.output, 'prepare', prep, initial,
                   dict(harness=read('git', 'rev-parse', 'HEAD'), source=str(source)), limit=8192)}
        check(0 < model.stat().st_size < 2 << 30, 'slice size')
        fingerprint = digest(model)
        for label, root, rev in builds:
            binary = root/'les/build/bin'
            cmd = [f'DYLD_LIBRARY_PATH={binary}:{Path.home()}/.local/libomp/lib', 'DYLD_PRINT_LIBRARIES=1',
                   'GGML_METAL_SHARED_BUFFERS_ENABLE=1', str(binary/'llama-completion'), '-m', str(model),
                   '-f', str(prompt), '-no-cnv', '--no-display-prompt', '-n', '128', '--ignore-eos', '--temp', '0',
                   '-s', '42', '--fit', 'off', '-c', '4096', '-b', '512', '-ub', '512', '-t', '4', '-tb', '4',
                   '-ngl', '99', '--perf', '-lv', '4', '-nr']
            meta = dict(revision=rev, model_sha=fingerprint, input_hash=sha(prompt),
                        binary=sha(binary/'llama-completion'), library=sha(binary/'libllama.dylib'))
            bench.guard(bench.memory(), initial)
            results[label] = bench.measure(args.output, label, cmd, initial, meta, limit=8192)
            check(digest(model) == fingerprint and sha(prompt) == meta['input_hash'], 'input changed')
            bench.guard(bench.memory(), initial)
            log = (args.output/(label+'.log')).read_text(errors='replace')
            check(not re.search('MoE cache size =|MoE slot bank|moe_cache_reader:|lookahead-prefetch:|'
                                'pack_layers=|out of memory|MTL0_Private', log, re.I), 'unexpected path')
            for marker in ('MTL0 (Apple M5)', 'offloaded 5/5', 'OPENMP = 1', '/.local/libomp/lib/libomp.dylib',
                           'n_threads = 4 (n_threads_batch = 4)', 'MTL : EMBED_LIBRARY = 1',
                           str(binary/'libllama.'), str(binary/'libggml-metal.'), str(binary/'libggml-cpu.')):
                check(marker in log, 'missing '+marker)
            for key, value in [('n_layer', 4), ('n_expert', 16), ('n_expert_used', 8)]:
                check(re.search(r'print_info: '+key+r'\s+= '+str(value)+r'\b', log), key)
            counts = re.findall(r'common_perf_print:\s+(?:prompt )?eval time\s*=\s*[\d.]+ ms /\s*(\d+) (?:tokens|runs)', log)
            check(counts == ['28', '127'] and (args.output/(label+'.out')).stat().st_size > 0, 'incomplete generation')
        check(results['plain']['sha'] == results['plain-updated']['sha'], 'generated bytes differ')
        dump(args.output/'result.json', dict(model_sha=fingerprint, results=results))
        print(now(), 'COMPLETE', results['plain']['sha'], flush=True)


if __name__ == '__main__':
    main()
