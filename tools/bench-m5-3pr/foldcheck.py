"""Recheck the saved folded slice against its source using float64 butterflies."""
import json
from pathlib import Path
import sys
from plain import digest
from compare import ROOT, bench, check

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'gguf-py'))
from gguf import GGUFReader, dequantize
import numpy as np


def verify(folder):
    check(folder.resolve().parent == ROOT, 'not an experiment')
    file = folder/'fold.gguf'
    check(digest(file) == json.loads((folder/'fixtures.json').read_text())[file.name], 'fixture changed')
    source = {t.name:t for t in GGUFReader(ROOT/'models'/bench.ORIGINAL).tensors}
    model = GGUFReader(file)
    names = model.fields['prism.hadamard.weight_names'].contents()
    check(set(names) == {f'blk.{i}.ffn_down_exps.weight' for i in range(4)}, 'fold list')
    check(model.fields['prism.hadamard.block_size'].contents() == 64, 'block width')
    weights = {t.name:t.data for t in model.tensors}
    for name in names:
        original = source[name]
        reference = dequantize(original.data[:16], original.tensor_type)
        folded = weights[name]
        check(reference.shape == folded.shape and folded.dtype == np.float16, 'shape')
        check(np.isfinite(folded).all() and np.isfinite(reference).all(), 'nonfinite element')
        errors = energy = 0.0
        worst = 0.0
        for ref, w in zip(reference, folded):
            x = w.astype(np.float64).reshape(-1,64)
            for width in (1,2,4,8,16,32):
                halves = x.reshape(-1,2,width)
                a, b = halves[:,0].copy(), halves[:,1].copy()
                halves[:,0] = a+b
                halves[:,1] = a-b
            diff = x.reshape(ref.shape)/8 - ref
            errors += np.square(diff).sum()
            energy += np.square(ref.astype(np.float64)).sum()
            worst = max(worst,float(np.abs(diff).max()))
        relative = (errors/energy)**0.5
        print(name, folded.size, 'finite values, relative L2', relative, 'max abs', worst)
        check(relative < 0.001, 'inverse projection error')


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
