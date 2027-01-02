"""Bounded synthetic execution. The fit functions themselves consume projected tensors only."""
from dataclasses import asdict
import sys

import torch

from . import synthetic as toy
from .artifacts import digest, encode, outside_project, read_checkpoint, save_checkpoint, source_digest, write_json
from .config import Recipe, check_design
from .encoders import StageOne
from .forecasting import Forecast, fit_forecast
from .inputs import require
from .optimization import fit_static, seeded
from .readouts import Readouts, cross_fit, features, fit_readouts


def _build(stage, recipes):
    cfg = recipes[stage-1]
    if stage == 1:
        return StageOne(toy.AXES, cfg.width, cfg.radius_um)
    if stage == 2:
        return Forecast(cfg, treatment_width=2, markers=toy.AXES['spatial_protein'], n_types=2)
    static = cfg.width + 5
    phenotype = 1 + 2 + len(toy.AXES['spatial_protein']) + 2
    return Readouts(dict(static_baseline=static, predicted_state=static+cfg.width,
                         predicted_phenotypes=static+phenotype, combined=static+cfg.width+phenotype))


def _identity(stage):
    split = {'pretrain': toy.PRETRAIN}
    if stage >= 2:
        split['paired'] = toy.TRAIN
    if stage == 3:
        split['inner_holdouts'] = toy.INNER
    return digest(encode(dict(version='synthetic-fields-v1', split=split, axes=toy.AXES)))


def _restore(blob):
    meta = blob['meta']
    require(len(meta['recipes']) == meta['stage'] and meta['input_sha256'] == _identity(meta['stage']),
            'different input or split')
    recipes = [Recipe(**row) for row in meta['recipes']]
    require(type(meta['step']) is int and 0 < meta['step'] <= recipes[-1].steps, 'checkpoint step mismatch')
    models = {}
    for stage, state in blob['models'].items():
        model = seeded(lambda: _build(stage, recipes), 0)
        model.load_state_dict(state, strict=True)
        models[stage] = model.eval().requires_grad_(False)
    return recipes, models


def load_for_inference(path, expected_sha256):
    """Return frozen models for the toy feature dictionary. Never opens a platform config."""
    blob = read_checkpoint(path, expected_sha256)
    check_design(blob['meta']['stage'])
    return _restore(blob)[1]


def _prepare(stage, cfg, parent, resume):
    require(not (parent and resume), 'cannot specify both parent and resume')
    require(bool(resume) or bool(parent) == (stage > 1), 'expected previous-stage checkpoint')
    if not (parent or resume):
        return [cfg], {}, 0, None
    blob = read_checkpoint(*(parent or resume))
    require(blob['meta']['stage'] == (stage if resume else stage-1), 'wrong checkpoint stage')
    recipes, models = _restore(blob)
    require(cfg.width == recipes[0].width, 'incompatible latent width')
    if resume:
        old = recipes.pop()
        completed = blob['meta']['step']
        require(cfg.steps > completed and cfg.steps >= old.steps and asdict(cfg) == {**asdict(old), 'steps': cfg.steps},
                'resume requires the same recipe and remaining steps')
        return recipes + [cfg], models, completed, blob['optimizer']
    require(blob['meta']['step'] == recipes[-1].steps, 'incomplete parent stage')
    return recipes + [cfg], models, 0, None


def _run(stage, destination, cfg, *, parent=None, resume=None, checkpoint_at=None):
    recipes, models, start, optimizer = _prepare(stage, cfg, parent, resume)
    require(checkpoint_at is None or (type(checkpoint_at) is int and start < checkpoint_at < cfg.steps),
            'checkpoint must be inside the remaining step interval')
    if stage not in models:
        models[stage] = seeded(lambda: _build(stage, recipes), cfg.seed)
    net = models[stage].train().requires_grad_(True)
    if stage == 1:
        net.teacher.requires_grad_(False).eval()
    initial = [p.detach().clone() for p in net.parameters() if p.requires_grad]
    params = [asdict(c) for c in recipes]
    meta = dict(schema=1, method='tme_jepa', purpose='synthetic', stage=stage, step=cfg.steps,
                start_step=start, recipes=params, config_sha256=digest(encode(params)), checkpoint_at=checkpoint_at,
                input_sha256=_identity(stage), source_sha256=source_digest(), device='cpu',
                torch=str(torch.__version__), python=sys.version.split()[0], selection='fixed_last_step',
                parent_sha256=parent[1] if parent else None, resume_sha256=resume[1] if resume else None)
    destination.mkdir(mode=0o700, exist_ok=False)
    try:
        write_json(destination / 'plan.json', meta)
        audit = []
        with (destination / 'loss.jsonl').open('xb') as stream:
            def log(row):
                stream.write(encode(row) + b'\n')
                stream.flush()

            def checkpoint(step, opt):
                if step == checkpoint_at:
                    path = destination / f'step-{step}.npz'
                    pin = save_checkpoint(path, dict(meta, step=step), models, opt.state_dict())
                    write_json(path.with_suffix('.json'), dict(step=step, checkpoint_sha256=pin, complete=False))

            options = dict(start=start, optimizer_state=optimizer, log=log, checkpoint=checkpoint)
            if stage == 1:
                history, state = fit_static(net, toy.static_fields(), toy.PRETRAIN, cfg, **options)
            else:
                encoder = models[1].online
                base, future = toy.paired_fields()
                if stage == 2:
                    history, state = fit_forecast(net, encoder, base, future, toy.TRAIN, cfg, **options)
                else:
                    # The full-cohort forecaster is for NEW patients only, never for clinical training rows.
                    rows, audit = cross_fit(encoder, lambda: _build(2, recipes), base, future,
                                            toy.TRAIN, toy.INNER, toy.PRETRAIN, recipes[1], draws=cfg.draws)
                    labels = {k: int(i % 3 == 0) for i, k in enumerate(toy.TRAIN)}
                    history, state = fit_readouts(net, rows, labels, toy.TRAIN, cfg, **options)
        final = [p.detach() for p in net.parameters() if p.requires_grad]
        delta = sum((x-y).double().square().sum().item() for x, y in zip(initial, final, strict=True)) ** .5
        require(delta > 0 and any(r['grad_norm'] > 0 for r in history), 'no trainable update')
        checkpoint = destination / 'checkpoint.npz'
        pin = save_checkpoint(checkpoint, meta, models, state)
        frozen = load_for_inference(checkpoint, pin)
        _check_predictions(frozen, cfg)
        receipt = dict(stage=stage, purpose='synthetic', updates=len(history), total_steps=cfg.steps,
                       final_loss=history[-1]['loss'], parameter_delta_l2=delta, inner_fits=audit,
                       checkpoint_sha256=pin, readback_verified=True, scored=False, rankable=False)
        write_json(destination / 'receipt.json', receipt)
        return receipt
    except Exception as exc:
        write_json(destination / 'failure.json', {'stage': stage, 'error': type(exc).__name__})
        raise


@torch.no_grad()
def _check_predictions(models, cfg):
    new = toy.example('unseen', 201)
    encoder = models[1].online
    require(torch.isfinite(encoder(new.field)).all(), 'invalid static readback')
    if 2 in models:
        x = features(encoder, models[2], new, draws=cfg.draws, seed=cfg.seed)
        require(all(torch.isfinite(v).all() for v in x.values()), 'invalid forecast readback')
        if 3 in models:
            require(all(torch.isfinite(v) for v in models[3](x).values()), 'invalid readout')


def run_synthetic(stage, output, cfg, *, parent=None, resume=None, checkpoint_at=None):
    """One stage or an ordered run. Output directories are exclusive; restart always uses a new one."""
    check_design(3 if stage == 'all' else stage)
    out = outside_project(output)
    if stage != 'all':
        return [_run(stage, out, cfg, parent=parent, resume=resume, checkpoint_at=checkpoint_at)]
    require(parent is None and resume is None, 'use one explicit stage for checkpoint input')
    require(checkpoint_at is None or (type(checkpoint_at) is int and 0 < checkpoint_at < cfg.steps),
            'checkpoint must be inside the step interval')
    out.mkdir(mode=0o700, exist_ok=False)
    reports = []
    for index in (1, 2, 3):
        dest = out / f'stage{index}'
        result = _run(index, dest, cfg, parent=parent, checkpoint_at=checkpoint_at)
        reports.append(result)
        parent = (dest / 'checkpoint.npz', result['checkpoint_sha256'])
    return reports
