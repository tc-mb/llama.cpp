"""Summarize per-layer diagnostic rows for a given series."""
from pathlib import Path
from collections import Counter
import sys
import re

root = Path(__file__).resolve().parents[3] / 'build-les2' / 'runs' / sys.argv[1]
for log in sorted(root.glob('*.log')):
    if not log.with_suffix('.json').exists():
        continue
    layers = [Counter({k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', line)})
              for line in log.read_text().splitlines() if line.startswith('MEASURE ')]
    assert len(layers) == 40 and all(z['n'] == 127 for z in layers)
    print(log.name)
    for a, b in [(0, 40), (0, 1), (1, 3), (3, 10), (10, 35), (35, 40)]:
        row = sum(layers[a:b], Counter())
        out = {k: round(row[k] / 127 / (1e6 if k in ('wait', 'disk', 'possible', 'elapsed') else 1), 2)
               for k in ('cold', 'mix', 'wait_layer', 'demand_layer', 'elapsed', 'wait', 'disk', 'possible')}
        pct = [round(100 * row[f'used{k}'] / max(1, row[f'need{k}'])) for k in range(8)]
        print(a, b - 1, *out.values(), pct)
