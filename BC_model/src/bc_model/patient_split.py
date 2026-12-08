import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter, defaultdict

SPLITS = ('train', 'validation', 'test')
WEIGHTS = (70, 15, 15)
COHORTS = {
 'hcc': ('hcc','development'), 'hccspacialmultimodal': ('hcc','development'),
 'tonic': ('tonic','development'), 'tnbctonicimaging': ('tonic','development'),
 'cscc': ('cscc','development'), 'cscccosmx': ('cscc','development'),
 'hnscc': ('hnscc','development'), 'hnsccgeomx': ('hnscc','development'), 'gse246613': ('gse246613','development'),
 'tnbc473': ('tnbc473','external'), 'tnbc4739739': ('tnbc473','external'),
 'braf': ('braf','external'), 'brafgbmnucleispatial': ('braf','external'),
 'melanoma': ('melanoma','external'), 'melanomaslideseq': ('melanoma','external'),
 'pancancerici': ('pancancerici','external'), 'pancancerimmunotherapy': ('pancancerici','external'),
 'gse111672': ('gse111672','external'), 'smart': ('smart','excluded'),
 'tnbcchemogeomx': ('smart','excluded'), 'sthelar': ('sthelar','excluded'), 'sthelarmultitissue': ('sthelar','excluded'),
}


def text(value, field):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(field + ' must be a nonempty trimmed string')
    if len(value) > 1024 or any(unicodedata.category(ch).startswith('C') for ch in value):
        raise ValueError(field + ' is too long or contains a control character')
    if value.casefold() in {'nan', 'none', 'na', 'n/a', 'n.a.', 'null', '<na>', 'unknown', 'unk', 'unavailable', 'missing', 'unassigned', 'not available', 'not applicable', 'patient', 'sample', 'placeholder', 'tbd', '-', '?', '未知', '未填写'}:
        raise ValueError(field + ' is a placeholder')
    return value


def namespace(cohort, identity):
    value = json.dumps([cohort, identity], ensure_ascii=True, separators=(',', ':'))
    if len(value) > 1024:
        raise ValueError('namespaced identifier exceeds manifest limit')
    return value


def allocate(sizes):
    """Minimize overall error first, then within-stratum squared error."""
    if not sizes or any(n < 3 for n in sizes):
        raise ValueError('cannot stratify: each stratum needs at least 3 patients')
    total, k = sum(sizes), len(sizes)
    candidates = []
    for train in range(k, total - 2 * k + 1):
        for val in range(k, total - train - k + 1):
            counts = (train, val, total - train - val)
            score = sum((100 * count - total * weight) ** 2 for count, weight in zip(counts, WEIGHTS))
            candidates.append((score, counts))
    minimum = min(score for score, _ in candidates)
    targets = [counts for score, counts in candidates if score == minimum]
    limits = tuple(max(target[i] for target in targets) for i in range(3))
    states = {(0, 0): (0, ())}
    processed = 0
    for n in sizes:
        next_states = {}
        for train in range(1, n - 1):
            for val in range(1, n - train):
                test = n - train - val
                local = sum((100 * count - n * weight) ** 2 for count, weight in zip((train, val, test), WEIGHTS))
                for (a, b), (cost, path) in states.items():
                    x, y = a + train, b + val
                    z = processed + n - x - y
                    if x > limits[0] or y > limits[1] or z > limits[2]:
                        continue
                    candidate = (cost + local, path + ((train, val, test),))
                    if (x, y) not in next_states or candidate < next_states[x, y]:
                        next_states[x, y] = candidate
        states = next_states
        processed += n
    choices = [(states[(t[0], t[1])], t) for t in targets if (t[0], t[1]) in states]
    if not choices:
        raise ValueError('cannot satisfy cohort and stratum allocation constraints')
    return min(choices)[0][1]



def create_split(data, seed):
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    if not isinstance(data, dict) or set(data) != {'cohorts', 'records'}:
        raise ValueError('input must contain exactly cohorts and records')
    if not isinstance(data['cohorts'], list) or not data['cohorts']:
        raise ValueError('cohorts must be nonempty')
    roles = {}
    identities = set()
    for c in data['cohorts']:
        if not isinstance(c, dict) or set(c) != {'dataset_id', 'role'}:
            raise ValueError('cohort requires dataset_id and role')
        name = text(c['dataset_id'], 'dataset_id')
        role = c['role']
        if name in roles or role not in ('development', 'external'):
            raise ValueError('duplicate cohort or invalid role')
        normalized = ''.join(x for x in name.casefold() if x.isalnum())
        if normalized not in COHORTS:
            raise ValueError('unknown cohort; only explicitly whitelisted IDs are accepted: ' + name)
        identity, policy = COHORTS[normalized]
        if identity in identities:
            raise ValueError('duplicate cohort aliases: ' + name)
        identities.add(identity)
        if policy == 'excluded' or (policy == 'external' and role != 'external'):
            raise ValueError('cohort excluded or restricted to external: ' + name)
        roles[name] = role
    if not isinstance(data['records'], list) or not data['records']:
        raise ValueError('records must be nonempty')
    patients, samples, records = {}, set(), []
    for row in data['records']:
        if not isinstance(row, dict) or set(row) != {'dataset_id', 'patient_id', 'sample_id', 'stratum'}:
            raise ValueError('record requires dataset_id, patient_id, sample_id and stratum')
        c, p, s = (text(row[k], k) for k in ('dataset_id', 'patient_id', 'sample_id'))
        if c not in roles:
            raise ValueError('unknown dataset_id: ' + c)
        label = row['stratum']
        if roles[c] == 'development' or label is not None:
            label = text(label, 'stratum')
        if (c, s) in samples:
            raise ValueError('duplicate or conflicting sample identity: ' + c + '/' + s)
        samples.add((c, s))
        if (c, p) in patients and patients[c, p] != label:
            raise ValueError('conflicting patient stratum: ' + c + '/' + p)
        patients[c, p] = label
        records.append((c, p, s, label))
    assignment, summaries = {}, {}
    for c in sorted(roles):
        groups = defaultdict(list)
        for (cohort, patient), label in patients.items():
            if cohort == c:
                groups[label].append(patient)
        if not groups:
            raise ValueError('cohort has no patients: ' + c)
        labels = sorted(groups, key=lambda x: (x is not None, x or ''))
        allocations = dict(zip(labels, allocate([len(groups[label]) for label in labels]))) if roles[c] == 'development' else {}
        for label in labels:
            group = sorted(groups[label])
            if roles[c] == 'external':
                for p in group:
                    assignment[c, p] = 'test'
                continue
            if len(group) < 3:
                raise ValueError('cannot stratify ' + c + '/' + label + ': at least 3 patients required')
            key = json.dumps([seed, c, label], ensure_ascii=True, separators=(',', ':')).encode()
            random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big')).shuffle(group)
            start = 0
            for split, count in zip(SPLITS, allocations[label]):
                for p in group[start:start + count]:
                    assignment[c, p] = split
                start += count
        strata = []
        total = Counter()
        for label in sorted(groups, key=lambda x: (x is not None, x or '')):
            counts = Counter(assignment[c, p] for p in groups[label])
            total.update(counts)
            strata.append({'stratum': label, 'patients': len(groups[label]), 'splits': {s: counts[s] for s in SPLITS}})
        summaries[c] = {'role': roles[c], 'patients': sum(map(len, groups.values())), 'splits': {s: total[s] for s in SPLITS}, 'strata': strata}
    result = []
    for c, p, s, label in sorted(records, key=lambda r: r[:3]):
        result.append({'dataset_id': c, 'raw_patient_id': p, 'raw_sample_id': s, 'patient_id': namespace(c, p), 'sample_id': namespace(c, s), 'stratum': label, 'split': assignment[c, p]})
    return {'format': 'bc_patient_split_v1', 'seed': seed, 'target_ratios': dict(zip(SPLITS, (0.7, 0.15, 0.15))), 'cohorts': summaries, 'records': result}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Split audited patient/sample mappings')
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args(argv)
    try:
        with open(args.input, encoding='utf-8') as f:
            data = json.load(f)
        result = create_split(data, args.seed)
        encoded = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
        with open(args.output, 'x', encoding='utf-8') as f:
            f.write(encoded)
    except (ValueError, OSError) as exc:
        parser.exit(2, 'patient_split: ' + str(exc) + '\n')


if __name__ == '__main__':
    main()

