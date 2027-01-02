"""Shared forecasting protocol reader for discovery and v1 inputs. No grants here."""
import hashlib

from .local import check, mapping, read, token


_IDENTITY = ('id', 'unit', 'target', 'input_phase', 'target_phase', 'metric')
_VERSIONS = ('cohort_version', 'split_version')
_REQUIRED = (*_VERSIONS, 'phenotype_rules', 'budget', 'failure_rule', 'allowed_features')


def forecast(base, task):
    """Return the internal spec and an allowlisted public card from the same bytes."""
    path = base / 'forecasting' / (token(task) + '.yaml')
    raw = read(path)
    spec = mapping(raw)
    check(spec.get('id') == task, 'protocol ID does not match filename')
    status = spec.get('status')
    check(status in ('pending', 'approved'), 'unknown protocol status')
    card = {k: token(spec.get(k)) for k in _IDENTITY}
    missing = [k for k in _REQUIRED if not spec.get(k)]
    for k in _VERSIONS:
        card[k] = token(spec[k]) if k not in missing else None
    if 'allowed_features' not in missing:
        features = spec['allowed_features']
        check(isinstance(features, list), 'expected a feature allowlist')
        names = {token(k).casefold() for k in features}
        check(len(names) == len(features), 'duplicate feature in allowlist')
        forbidden = {spec['target'].casefold(), 'target', 'truth', 'label', 'outcome'}
        check(not forbidden.intersection(names), 'target cannot be an input')
    if status == 'approved':
        check(not missing and spec['unit'] == 'patient' and spec['metric'] == 'patient_mae'
              and spec['input_phase'] == 'baseline' and spec['target_phase'] == 'early_on_treatment',
              'protocol not approved or incompatible')
    card.update(status=status, missing_fields=missing, protocol_sha256=hashlib.sha256(raw).hexdigest())
    return spec, card


def forecasts(base):
    """Only direct protocol files; never search assets or historical runs."""
    directory = base / 'forecasting'
    check(directory.resolve(strict=True) == directory and directory.is_dir(), 'invalid forecasting directory')
    for path in sorted(directory.iterdir()):
        if path.suffix == '.yaml':
            yield forecast(base, path.stem)
