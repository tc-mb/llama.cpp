"""Summarize paired measurements, using the portable CSV or the original run logs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('series')
parser.add_argument('baseline')
parser.add_argument('candidates', nargs='+')
parser.add_argument('--resume', action='append', default=[], metavar='SERIES:CASES',
                    help='use a separate batch for the specified cases, e.g. retry:t2,t3')
parser.add_argument('--csv', action='store_true', help='read runs.csv instead of local JSON records')
parser.add_argument('--cases', help='comma-separated subset of cases')
parser.add_argument('--rounds', type=int, help='require this many pairs per case')
parser.add_argument('--ranges', action='store_true', help='include min and max for each metric')
args = parser.parse_args()


replacements = {}
for spec in args.resume:
    series, case_list = spec.split(':', 1)
    for case in case_list.split(','):
        replacements[case] = series


def selected(series, case):
    return (series == replacements.get(case, args.series) and
            (not args.cases or case in args.cases.split(',')))


def read_rows():
    if not args.csv:
        for series in sorted({args.series, *replacements.values()}):
            root = here.parents[2] / 'build-les2/runs' / series
            for file in sorted(root.glob('r*.json')):
                row = json.loads(file.read_text())
                if selected(series, row['case']):
                    yield row
        return
    with (here / 'runs.csv').open() as f:
        for row in csv.DictReader(f):
            if not row['run'].startswith('r'):
                continue
            phase, _, case, arm = row['run'].split('.')
            if not selected(row['series'], case):
                continue
            if row['status'] != 'ok':
                raise ValueError('incomplete measurement: ' + row['run'])
            yield dict(phase=phase, case=case, arm=arm, sha256=row['output_sha256'],
                       pp=float(row['pp']), tg=float(row['tg']), real_s=float(row['wall_s']),
                       peak_mib=float(row['peak_mib']), read_mib=float(row['read_mib']))


def compare(a, b):
    if not a or a.keys() != b.keys() or (args.rounds and len(a) != args.rounds):
        raise ValueError('missing pairs')
    if len({d['sha256'] for d in [*a.values(), *b.values()]}) != 1:
        raise ValueError('outputs differ')

    def delta(field):
        return median(b[k][field] / a[k][field] for k in a)

    def fmt(field):
        def value(rows):
            values = [d[field] for d in rows.values()]
            bounds = f' [{min(values):.2f}, {max(values):.2f}]' if args.ranges else ''
            return f'{median(values):.2f}' + bounds
        return f'{value(a)} → {value(b)} ({delta(field)-1:+.2%})'

    wins = sum(b[k]['tg'] > a[k]['tg'] for k in a)
    print('pp', fmt('pp'), 'tg', fmt('tg'), f'{wins}/{len(a)}', 'wall', fmt('real_s'),
          'peak', fmt('peak_mib'), 'disk', fmt('read_mib'))
    return [delta(k) for k in ('pp', 'tg', 'real_s', 'read_mib')], wins


data = {}
for row in read_rows():
    key = (row['case'], row['arm'])
    bucket = data.setdefault(key, {})
    if row['phase'] in bucket:
        raise ValueError('repeated round')
    bucket[row['phase']] = row
required = {case for case, _ in data}.union(replacements)
cases = args.cases.split(',') if args.cases else sorted(required)
if not cases:
    raise ValueError('no measurements found')
for arm in args.candidates:
    print(args.series, *args.resume, args.baseline, '->', arm)
    changes = []
    wins = pairs = 0
    for case in cases:
        print(case, end=' ')
        a = data[case, args.baseline]
        ratios, count = compare(a, data[case, arm])
        changes.append(ratios)
        wins += count
        pairs += len(a)
    print('case geo pp / tg / wall / disk',
          *[f'{math.exp(sum(map(math.log, ratios))/len(ratios))-1:+.2%}' for ratios in zip(*changes)],
          f'  tg wins {wins}/{pairs}')
