"""Offline inputs for the llama.cpp SPEED-Bench client, qualitative split."""
import hashlib
import json
import re
from collections import Counter

import pyarrow.parquet as pq

PER_CATEGORY = 3
SOURCES = {
    'qualitative.parquet': 'bb5ddc59123d0d3aebfb5bd70654dd6b56dde00a44b27153f408616073d08afb',
    'cnn.src': '04e322d2634a96dba76bf9a6294fbbe48e0b36abeae43f13d86ba2c3bebffe4e',
    'mt.src': '1a1e433acf7e2ef013b5001b60fd8e48bc3e4202460727e25b2ea8575aae7d80',
    'role.src': '09e60ffcbb15a6cd94cba56b287113aa1a12bab6a5b42623370c053e60aecc66',
    'desc.src': '3de3747f40a79a503a4bddbd6a6fc3711c9e4060e6e321e0b6c7bc24f3257862',
}
PLACEHOLDER = 'FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH'


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',',':')).encode()
    return hashlib.sha256(data).hexdigest()


def load_samples(root, client):
    for f,checksum in SOURCES.items():
        if hashlib.sha256((root/f).read_bytes()).hexdigest() != checksum:
            raise ValueError('unexpected data file '+f)

    def lines(name):
        return [json.loads(s) for s in (root/name).read_text().splitlines() if s.strip()]

    mt, roles = lines('mt.src'), lines('role.src')
    profiles = json.loads((root/'desc.src').read_text())
    articles = {r['id']:r['article'] for r in pq.read_table(root/'cnn.src',columns=['id','article']).to_pylist()}
    groups, index, skipped = {}, [], Counter()
    # Match AIPerf speed_bench_prepare.py's qualitative rules for the selected public sources.
    for i,row in enumerate(pq.read_table(root/'qualitative.parquet').to_pylist()):
        cat = row['category']
        group = groups.setdefault(cat, [])
        if len(group) == PER_CATEGORY:
            continue
        source, sid = row['source'], row['src_id']
        if 'cais/hle' in source:
            skipped[cat] += 1
            continue
        turns = row['turns']
        masked = turns[0].startswith(PLACEHOLDER)
        if masked:
            template = turns[0].removeprefix(PLACEHOLDER+'\n\n')
            if 'abisee/cnn_dailymail' in source:
                turns = [template.format(article=articles[sid])]
            elif 'mtbench101/mt-bench-101' in source:
                turns = [m['user'] for m in mt[int(sid.rsplit('_',1)[1])]['history']]
            elif 'ZenMoore/RoleBench' in source:
                ids = [int(k) for k in re.findall(r'_(\d+)',sid)][:len(turns)]
                rows = [roles[j] for j in ids]
                role = rows[0]['role']
                turns = [template.format(role_name=role, role_description_and_catchphrases=profiles[role]) +
                         '\n' + rows[0]['question']]
                turns += [r['question'].removeprefix(role+', ').removeprefix(' '+role+',') for r in rows[1:]]
            else:
                raise ValueError(source)
        clean = client.extract_turns({'turns':turns})
        if len(clean) != len(turns) or any('SPECDEC_BENCH' in t for t in clean):
            raise ValueError('unresolved source '+str(i))
        sample = client.Sample(row['question_id'],cat,clean)
        group.append(sample)
        index.append(dict(row=i, id=sample.id, category=cat, position=len(group), turns=len(clean),
                          subcategory=row['sub_category'], source=source, source_id=sid, resolved=masked,
                          inputs_sha256=digest(clean), preview=' '.join(clean[0].split())[:100]))
    if (len(groups) != 11 or any(len(g) != PER_CATEGORY for g in groups.values()) or
            len({x['id'] for x in index}) != 11 * PER_CATEGORY):
        raise ValueError('incomplete split')
    return groups, index, dict(skipped)
