"""Make a fixed-budget candidate from aggregate demand histograms.

MC traces are used only for calibration. No token ids or expert sequences are
included in the output. The LRU estimate deliberately excludes LES prefetch.
"""
import struct


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(path, tokens, small_demands):
    with path.open('rb') as stream:
        def read(fmt):
            fmt = '<'+fmt
            return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))

        magic, layers, top, count = read('4sIII')
        require((magic, layers, top) == (b'MCT1', 40, 8) and 0 < count <= 40, 'model or trace format')
        groups = []
        for _ in range(count):
            device, experts, n = read('III')
            require(device == 0 and experts == 256 and 0 < n <= layers, 'unexpected layer group')
            members = list(read(f'{n}I'))
            _, _, _, _, _, parts = read('ddQQQI')
            require(0 < parts <= 4, 'unexpected expert layout')
            sizes = list(read(f'{parts}Q'))
            groups.append(dict(layers=sorted(members), sizes=sizes))
        require(sorted(il for g in groups for il in g['layers']) == list(range(layers)), 'missing layers')
        require(sum(len(g['layers'])*sum(g['sizes']) for g in groups) == 18600*2**20//256,
                'unexpected expert byte count')

        lookups = [[] for _ in range(layers)]
        shapes = []
        unique = 0
        while True:
            header = stream.read(12)
            if not header:
                break
            il, width, n = struct.unpack('<iii', header)
            require(0 <= il < layers and width == top and 0 < n <= 512*top and n % top == 0,
                    'unexpected router dimensions')
            lookup = read(f'{n}i')
            require(min(lookup) >= 0 and max(lookup) < experts, 'invalid expert')
            lookups[il].append(lookup)
            shapes.append((il, n//top))
            if n <= 8*top:
                unique += len(set(lookup))

    # The cache does not issue slot lookups for batches above max_batch (32).
    # The prompt's last layer may still look up just the cropped output row.
    # Verify the entire ordered decode suffix and reconcile all small lookups.
    require(tokens > 32, 'expected a prompt larger than the slot lookup limit')
    decode = [(il, 1) for _ in range(127) for il in range(layers)]
    prefix = shapes[:-len(decode)]
    print('trace rows', len(shapes), 'prefix shapes', prefix, 'unique', unique, flush=True)
    require(shapes[-len(decode):] == decode, 'missing or unordered decode layers')
    require([il for il,_ in prefix] in (list(range(layers)), list(range(layers))+[layers-1]) and
            all(n in (1, 2) for _,n in prefix), 'unexpected warmup or cropped output')
    require(unique == small_demands, 'trace and small-batch hit/miss totals differ')
    histograms = []
    for sequence in lookups:
        # Exclude warmup and prefill. Each step checks all eight demands
        # against the same prior state before refreshing their LRU order.
        require(len(sequence) >= 128, 'incomplete layer history')
        stack = []
        counts = [0]*(experts+1)
        for step in sequence[-127:]:
            used = set(step)
            require(len(step) == len(used) == top, 'incomplete single-token decode')
            positions = {e: i for i, e in enumerate(stack)}
            for expert in step:
                counts[positions.get(expert, experts)] += 1
            stack = list(reversed(step)) + [e for e in stack if e not in used]
        histograms.append(counts)
    return dict(groups=groups, histograms=histograms, prefix=prefix, unique=unique, decode_rows=len(decode))


def estimate(counts, layer, base):
    # Layer 0 can retain all 256 experts in the existing shared bank.
    slots = 256 if layer == 0 else base+8
    return sum(counts[slots:])


def solve(groups, histograms, base):
    require(base in (48, 80), 'unknown window')
    # Use 8-slot steps. Keep at least 32 physical slots in every layer
    # for prefill writeback. Conserve the sum in each quantization group.
    spread = 16 if base == 48 else 32
    result = [0]*40
    for group in groups:
        layers = group['layers']
        target = len(layers)*base
        states = {0:(0, 0, ())}
        for il in layers:
            lower, upper = (24, base) if il == 0 else (base-spread, base+spread)
            nxt = {}
            for w in range(lower, upper+1, 8):
                cost = estimate(histograms[il], il, w)
                for total, (miss, deviation, widths) in states.items():
                    if total+w > target:
                        continue
                    # Prefer the smallest change from uniform allocation on ties.
                    candidate = (miss+cost, deviation+(w-base)**2, widths+(w,))
                    if total+w not in nxt or candidate < nxt[total+w]:
                        nxt[total+w] = candidate
            states = nxt
        for il, w in zip(layers, states[target][2]):
            result[il] = w
        require(sum(result[il] for il in layers) == target, 'quantization group budget')
    require(sum(result) == base*40 and min(result) >= 24, 'window budget')
    return result


def plan(profiles):
    require(set(profiles) == {'t1', 't5'}, 'only t1 and t5 are calibration cases')
    groups = profiles['t1']['groups']
    require(groups == profiles['t5']['groups'], 'trace layouts differ')
    require(sorted(il for g in groups for il in g['layers']) == list(range(40)), 'incomplete group map')
    combined = [[0]*257 for _ in range(40)]
    for p in profiles.values():
        require(len(p['histograms']) == 40, 'missing layer')
        for il, row in enumerate(p['histograms']):
            require(len(row) == 257 and sum(row) == 127*8 and min(row) >= 0, 'invalid histogram')
            combined[il] = [a+b for a,b in zip(combined[il], row)]
    return {str(base):solve(groups, combined, base) for base in (48, 80)}


def override(widths):
    return 'LLAMA_MOE_LAYER_WINDOWS='+','.join(f'{i}:{w}' for i,w in enumerate(widths))
