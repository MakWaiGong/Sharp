"""Adapter for already-projected rna_to_adt_citeseq tensors; the operator alone loads/submits a view."""
import re

import torch
from torch import nn
from torch.nn import functional as F

from .encoders import StageOne
from .inputs import Field, Panel, Scope, keys, require
from .optimization import optimize, seeded


SCALE = 'log1p_raw_ADT_counts'


def _axes(view, split):
    require(view['entry_id'] == 'rna_to_adt_citeseq' and view['split'] == split and view['test_labels_included'] is False
            and type(view['fold']) is int and view['fold'] in (0, 1) and len(view['inputs']) == 1,
            'expected a single explicit rna_to_adt_citeseq fold and split')
    for k in ('view_sha256', 'protocol_sha256'):
        require(re.fullmatch('[0-9a-f]{64}', view[k]), 'invalid view binding')
    uid, unit = next(iter(view['inputs'].items()))
    require(unit['split'] == split and unit['paired_available'] is True and unit['target_masked'] is True
            and unit['load_truncated'] is False and unit['input_scale'] == 'raw_counts'
            and set(unit['modalities']) == {'rna'}, 'invalid RNA projection')
    rna = unit['modalities']['rna']
    ids, genes, adt = (tuple(unit[k]) for k in ('sample_ids', 'feature_names', 'target_feature_names'))
    require(all(keys(axis) for axis in (ids, genes, adt)) and len(genes) > 1 and all(i.startswith(uid + ':') for i in ids)
            and ids == tuple(unit['cell_ids']) == tuple(rna['cell_ids']) and genes == tuple(rna['feature_names'])
            and all(s.startswith('ADT_') for s in adt) and not any(s.startswith(('ADT_', 'HTO_')) for s in genes)
            and rna['expression'].shape == (len(ids), len(genes)), 'RNA or ADT axis mismatch')
    return uid, ids, genes, adt, rna['expression']


def _field(uid, ids, genes, x, indices):
    values = torch.as_tensor(x[indices].toarray(), dtype=torch.float32)
    require(torch.isfinite(values).all() and (values >= 0).all(), 'invalid RNA counts')
    scope = Scope(None, None, None, uid, 'cell', 'unassigned')
    panel = Panel(scope, tuple(ids[i] for i in indices), genes, values.log1p(), torch.ones_like(values, dtype=torch.bool))
    return Field({'single_cell': panel})


class RNAtoADT(nn.Module):
    def __init__(self, cfg, genes, adt, fold, protocol, training_unit, view_sha256):
        super().__init__()
        self.genes, self.adt, self.fold = genes, adt, fold
        self.protocol, self.training_unit = protocol, training_unit
        self.view_sha256 = view_sha256
        self.static = StageOne({'single_cell': genes}, cfg.width, cfg.radius_um)
        self.head = nn.Linear(cfg.width, len(adt))

    def forward(self, field):
        z = self.static.online(field, phase='unassigned')
        return F.softplus(self.head(z))


def fit_rna_to_adt(train_view, cfg):
    """One independent fit. No validation or test objects accepted. No patient identities inferred."""
    uid, ids, genes, adt, x = _axes(train_view, 'train')
    require(type(train_view['targets']) is dict and set(train_view['targets']) == {uid}, 'missing paired training targets')
    target = train_view['targets'][uid]
    y = target['values']
    require(tuple(target['sample_ids']) == ids and tuple(target['feature_names']) == adt
            and target['scale'] == SCALE and y.shape == (len(ids), len(adt)), 'wrong training target axis or scale')
    net = seeded(lambda: RNAtoADT(cfg, genes, adt, train_view['fold'], train_view['protocol_sha256'],
                                  uid, train_view['view_sha256']), cfg.seed)

    def losses(indices, generator):
        field = _field(uid, ids, genes, x, indices)
        parts = net.static.loss(field, cfg, generator, phase='unassigned')
        values = torch.as_tensor(y[indices].toarray(), dtype=torch.float32)
        require(torch.isfinite(values).all() and (values >= 0).all(), 'invalid ADT targets')
        parts['paired_adt'] = F.smooth_l1_loss(net(field), values)
        return parts

    log, _ = optimize(net, cfg, len(ids), losses, after_step=lambda: net.static.update_teacher(cfg.ema_decay))
    return net, log


@torch.no_grad()
def predict_rna_to_adt(net, test_view, *, chunk_size=128):
    uid, ids, genes, adt, x = _axes(test_view, 'test')
    require(test_view['targets'] is None and test_view['fold'] == net.fold and uid != net.training_unit
            and test_view['view_sha256'] == net.view_sha256
            and test_view['protocol_sha256'] == net.protocol and genes == net.genes and adt == net.adt,
            'test targets present or fold, unit, protocol or features changed')
    require(type(chunk_size) is int and 0 < chunk_size <= 4096, 'invalid prediction chunk size')
    values = []
    for start in range(0, len(ids), chunk_size):
        indices = list(range(start, min(start + chunk_size, len(ids))))
        y = net(_field(uid, ids, genes, x, indices))
        require(torch.isfinite(y).all(), 'nonfinite ADT prediction')
        values.extend(y.tolist())
    return {uid: dict(sample_ids=list(ids), feature_names=list(adt), values=values, scale=SCALE)}
