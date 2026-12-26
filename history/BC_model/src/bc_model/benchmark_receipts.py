"""Read-only development evidence shared by status and the stdlib matrix exporter."""
import hashlib
import json

PRIOR = '8885aa341488e703916601faecf03ca96e520ea6a2c99e5c035887f24a4555e2'
EXTENSION = '59913d13d2edade5d911b6a4eaa824fe9bcda57c3261317b2abd0e3fce3061e0'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Changed release file: '+path.name)
    return json.loads(data)


def development(root, release='v3'):
    data = root/'docs/benchmark_data'
    doc = pinned(data/'public_v1.json', PRIOR)
    if release == 'v2':
        return doc
    if release != 'v3':
        raise ValueError('unknown release')
    ext = pinned(data/'stanford_ext_v3.json', EXTENSION)
    design = ext['design']
    cfg = design['cfg']
    spec = cfg['tracks']['stanford_annotation']
    if (design['prior'] != PRIOR or design['split'] != doc['splits']['stanford']
            or cfg['scope'] != doc['scope'] or cfg['tonic']['eligible_for_main']
            or [spec['reference'], *(r['method'] for r in ext['rows'])] != spec['methods']
            or len(ext['rows']) != 6 or set(spec['methods'][1:]) & {r['method'] for r in doc['rows']}):
        raise ValueError('incompatible Stanford extension')
    name = next(r['name'] for r in doc['rows'] if r['method'] == spec['reference'])
    doc['rows'].extend(dict(r,name=name) for r in ext['rows'])
    doc['extension'] = ext
    return doc
