"""Explicit single-drug vocabulary and reviewed regimen research contract.

No mapping table or clinical truth is inferred here. A JSON assertion is not
independent evidence; users must audit patient identity, treatment and timing.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch import nn


MAX_DRUGS = 4096
MAX_STAGES = 64
MAX_PER_STAGE = 64
V1_VERSION = 'bc-single-drug-vocabulary-v1'
V1_SHA256 = 'a76d92782a9a8cb1b930d17bb5312ccca09579a9d1288ac82fa8eecd1f629573'
V1_NAMES = ('nivolumab', 'ipilimumab', 'pembrolizumab', 'epirubicin', 'cyclophosphamide',
            'docetaxel', 'paclitaxel', 'carboplatin', 'cemiplimab', 'atezolizumab')
V3_VERSION = 'bc-single-drug-vocabulary-v3'
V3_SHA256 = '4c4912fd5ee84a7c99d9cbfbe52f1d765122e95ffca72a5f0c554d89955b1081'
V3_NAMES = V1_NAMES + ('cabozantinib', 'lenvatinib', 'durvalumab', 'tepotinib', 'gemcitabine')


def supported_vocabulary(version, sha256, names):
    """Accept only independently reviewed full version/hash/name bindings."""
    return ((version, sha256, tuple(names)) in (
        (V1_VERSION, V1_SHA256, V1_NAMES),
        (V3_VERSION, V3_SHA256, V3_NAMES),
    ))


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError('nonfinite JSON constant: ' + value)


def _text(value, name):
    if (not isinstance(value, str) or not value or value.strip() != value or len(value) > 1024
            or value.casefold() in {'unknown', 'unavailable', 'none', 'null', 'na', 'n/a', 'tbd', '?'}
            or any(ord(ch) < 32 for ch in value)):
        raise ValueError(name + ' must be an explicit non-placeholder string')
    return value


@dataclass(frozen=True)
class DrugVocabulary:
    version: str
    sha256: str
    names: tuple[str, ...]

    @classmethod
    def load(cls, path):
        path = Path(path).expanduser().resolve(strict=True)
        with path.open('rb') as handle:
            raw = handle.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError('drug vocabulary exceeds byte limit')
        try:
            doc = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique, parse_constant=_reject_constant)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError('drug vocabulary must be strict UTF-8 JSON') from exc
        if not isinstance(doc, dict):
            raise ValueError('drug vocabulary must be an object')
        version = _text(doc.get('schema_version'), 'drug vocabulary schema_version')
        drugs = doc.get('drugs')
        if not isinstance(drugs, list) or not 1 <= len(drugs) <= MAX_DRUGS:
            raise ValueError('drug vocabulary drugs must be a bounded nonempty array')
        names = []
        for index, row in enumerate(drugs):
            if not isinstance(row, dict) or type(row.get('drug_id')) is not int or row['drug_id'] != index:
                raise ValueError('drug IDs must be contiguous and ordered, starting at 0')
            names.append(_text(row.get('canonical_name'), 'drug canonical_name'))
        if len({name.casefold() for name in names}) != len(names):
            raise ValueError('drug canonical names must be unique')
        digest = hashlib.sha256(raw).hexdigest()
        # Each accepted handoff freezes its raw bytes and ordered names independently.
        if not supported_vocabulary(version, digest, names):
            raise ValueError('unsupported or modified drug vocabulary; v1 must match its frozen SHA256 and v3 its reviewed SHA256')
        return cls(version, digest, tuple(names))

    def matches(self, config):
        return (config.drug_vocabulary_version == self.version
                and config.drug_vocabulary_sha256 == self.sha256
                and config.drug_vocabulary_names == list(self.names))


def normalize_regimen(value, config, *, require_complete=False):
    """Validate and canonicalize one declaration; never infer unknown details.

    The order of stages is meaningful; IDs in one stage form an unordered set.
    ``unknown`` and ``unobserved`` remain distinct from explicit untreated.
    Dose, durations and non-drug intervention modeling are intentionally absent.
    """
    if value is None:
        if require_complete:
            raise ValueError('regimen mode requires an explicit reviewed regimen')
        return None
    keys = {'scope', 'status', 'stages', 'complete', 'order_confirmed', 'reviewed',
            'reviewed_by', 'evidence', 'non_drug_interventions'}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError('regimen must contain exactly the documented explicit fields; unsupported dose/timing fields are not ignored')
    if value['scope'] != 'post_baseline_target':
        raise ValueError('regimen scope must explicitly be post_baseline_target; never inferred baseline exposure')
    status = value['status']
    if status not in ('treated', 'untreated', 'unknown', 'unobserved'):
        raise ValueError('regimen status must be treated, untreated, unknown, or unobserved')
    for name in ('complete', 'order_confirmed', 'reviewed'):
        if type(value[name]) is not bool:
            raise ValueError('regimen.' + name + ' must be bool')
    if value['reviewed']:
        _text(value['reviewed_by'], 'regimen.reviewed_by')
        _text(value['evidence'], 'regimen.evidence')
    elif value['reviewed_by'] is not None or value['evidence'] is not None:
        raise ValueError('unreviewed regimen cannot declare reviewer/evidence')
    interventions = value['non_drug_interventions']
    if interventions is not None:
        if (not isinstance(interventions, list) or len(interventions) > MAX_PER_STAGE
                or any(not isinstance(item, str) or not item.strip() or item != item.strip() for item in interventions)
                or len(set(interventions)) != len(interventions)):
            raise ValueError('non_drug_interventions must be null or a unique list of names')
        interventions = sorted(interventions)
    stages = value['stages']
    if status in ('unknown', 'unobserved'):
        if stages is not None or value['complete'] or value['order_confirmed']:
            raise ValueError('unknown/unobserved regimen requires null stages and false completeness/order')
        normalized = None
    elif status == 'untreated':
        if stages != []:
            raise ValueError('explicit untreated requires an empty stage list')
        normalized = []
    else:
        if not isinstance(stages, list) or not 1 <= len(stages) <= MAX_STAGES:
            raise ValueError('treated regimen requires 1 to 64 explicitly ordered stages')
        if config is None or config.drug_vocabulary_names is None:
            raise ValueError('treated regimen requires a bound drug vocabulary')
        normalized = []
        for stage in stages:
            if not isinstance(stage, list) or not 1 <= len(stage) <= MAX_PER_STAGE:
                raise ValueError('each stage must be a nonempty bounded drug ID list')
            if any(type(i) is not int or not 0 <= i < len(config.drug_vocabulary_names) for i in stage):
                raise ValueError('stage contains invalid drug ID')
            if len(set(stage)) != len(stage):
                raise ValueError('duplicate drug ID within a stage')
            normalized.append(sorted(stage))
    result = {**value, 'stages': normalized, 'non_drug_interventions': interventions}
    if require_complete:
        if config is None or config.drug_vocabulary_names is None:
            raise ValueError('regimen mode requires a bound drug vocabulary')
        if (status not in ('treated', 'untreated') or not value['complete']
                or not value['order_confirmed'] or not value['reviewed'] or interventions != []):
            raise ValueError('regimen mode requires reviewed complete treatment, confirmed stage order, and explicit absence of non-drug interventions')
    return result


def regimen_key(value):
    if value is None:
        return None
    stages = value['stages']
    return (value['status'], None if stages is None else tuple(tuple(sorted(x)) for x in stages))


def regimen_declaration_key(value):
    """Audit all declarations across blocks; stage-internal order is immaterial."""
    if value is None:
        return None
    canonical = dict(value)
    if canonical.get('stages') is not None:
        canonical['stages'] = [sorted(stage) for stage in canonical['stages']]
    if canonical.get('non_drug_interventions') is not None:
        canonical['non_drug_interventions'] = sorted(canonical['non_drug_interventions'])
    return json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def condition_key(block):
    """Condition key after block validation; no alias to legacy condition_id."""
    if block.transition_mode == 'regimen':
        return ('regimen', regimen_key(block.regimen))
    return (block.transition_mode, int(block.condition_id))


def condition_fields(key):
    mode, value = key
    if mode == 'regimen':
        status, stages = value
        return {'transition_mode': mode, 'regimen': {'scope': 'post_baseline_target', 'status': status, 'stages': [list(s) for s in stages]}}
    return {'transition_mode': mode, 'condition_id': value}


def decode_condition(entry, config):
    if not isinstance(entry, dict):
        raise ValueError('invalid supervised treatment condition')
    mode = entry.get('transition_mode')
    if mode == 'regimen':
        if set(entry) != {'transition_mode', 'regimen'}:
            raise ValueError('invalid regimen supervision key')
        r = entry['regimen']
        if not isinstance(r, dict) or set(r) != {'scope', 'status', 'stages'}:
            raise ValueError('invalid regimen supervision key')
        candidate = {**r, 'complete': True, 'order_confirmed': True, 'reviewed': True,
                     'reviewed_by': 'checkpoint', 'evidence': 'checkpoint supervision declaration',
                     'non_drug_interventions': []}
        canonical = normalize_regimen(candidate, config, require_complete=True)
        if canonical['stages'] != r['stages']:
            raise ValueError('regimen supervision stages must be canonical')
        return ('regimen', regimen_key(canonical))
    if set(entry) != {'transition_mode', 'condition_id'}:
        raise ValueError('invalid legacy supervised treatment condition')
    condition = entry['condition_id']
    if (mode not in ('disabled', 'cohort', 'drug') or type(condition) is not int
            or not -1 <= condition < config.n_conditions or (mode == 'drug' and condition < 0)):
        raise ValueError('invalid legacy supervised treatment condition')
    return mode, condition


class RegimenEncoder(nn.Module):
    """One trainable embedding per drug; masked sum per stage and ordered GRU."""
    def __init__(self, n_drugs, d_model):
        super().__init__()
        self.drug_embedding = nn.Embedding(n_drugs, d_model)  # ID 0 is valid, no padding_idx.
        self.order = nn.GRU(d_model, d_model, batch_first=True)
        self.untreated = nn.Parameter(torch.zeros(d_model))

    def encode_stages(self, drug_ids, mask):
        if (drug_ids.dtype != torch.long or mask.dtype != torch.bool or drug_ids.shape != mask.shape
                or drug_ids.ndim != 2 or drug_ids.device != mask.device):
            raise ValueError('drug_ids and mask must be same-device long/bool [stages,slots]')
        if not bool(mask.any(dim=1).all()):
            raise ValueError('every stage must contain at least one unmasked drug')
        if bool(((drug_ids[mask] < 0) | (drug_ids[mask] >= self.drug_embedding.num_embeddings)).any()):
            raise ValueError('unmasked drug ID out of vocabulary')
        safe = torch.where(mask, drug_ids, torch.zeros_like(drug_ids))
        vectors = self.drug_embedding(safe)
        return torch.where(mask.unsqueeze(-1), vectors, torch.zeros_like(vectors)).sum(dim=1)

    def forward(self, regimen):
        if regimen['status'] == 'untreated':
            return self.untreated
        if regimen['status'] != 'treated':
            raise ValueError('unknown/unobserved regimen cannot be encoded as treated or untreated')
        stages = regimen['stages']
        width = max(map(len, stages))
        device = self.drug_embedding.weight.device
        ids = torch.zeros((len(stages), width), dtype=torch.long, device=device)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for index, stage in enumerate(stages):
            ids[index, :len(stage)] = torch.tensor(stage, dtype=torch.long, device=device)
            mask[index, :len(stage)] = True
        stage_vectors = self.encode_stages(ids, mask)
        _, hidden = self.order(stage_vectors.unsqueeze(0))
        return hidden[-1, 0]
