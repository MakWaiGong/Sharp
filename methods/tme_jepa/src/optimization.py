"""Bounded deterministic CPU updates. No data discovery, scoring or model selection."""
import torch

from .inputs import require


def seeded(factory, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return factory()


def optimize(net, cfg, size, loss_for, *, after_step=None, start=0, optimizer_state=None, log=None,
             checkpoint=None):
    """One random subset per update. Random streams indexed by absolute update, not callback order."""
    require(size > 0 and 0 <= start < cfg.steps, 'empty training set or exhausted step budget')
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate, foreach=False)
    if optimizer_state is not None:
        opt.load_state_dict(optimizer_state)
    history = []
    for step in range(start, cfg.steps):
        order = torch.Generator().manual_seed(cfg.seed + 2 * step + 1)
        noise = torch.Generator().manual_seed(cfg.seed + 2 * step + 2)
        indices = torch.randperm(size, generator=order)[:cfg.batch_size].tolist()
        opt.zero_grad(set_to_none=True)
        parts = loss_for(indices, noise)
        total = sum(parts.values())
        require(total.ndim == 0 and torch.isfinite(total), 'nonfinite or invalid loss')
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, cfg.clip_norm, error_if_nonfinite=True)
        opt.step()
        require(all(torch.isfinite(p).all() for p in params), 'nonfinite parameters')
        if after_step is not None:
            after_step()
        row = dict(step=step+1, loss=total.item(), grad_norm=norm.item(), **{k: v.item() for k, v in parts.items()})
        history.append(row)
        if log is not None:
            log(row)
        if checkpoint is not None:
            checkpoint(step+1, opt)
    net.eval()
    return history, opt.state_dict()


def mean_losses(losses):
    return {k: torch.stack([item[k] for item in losses]).mean() for k in losses[0]}


def fit_static(net, fields, train_ids, cfg, **options):
    """Model-side API: supplied baseline-only fields, not a platform grant or a split generator."""
    fields = tuple(fields)
    require(train_ids and len(set(train_ids)) == len(train_ids), 'invalid training membership')
    for field in fields:
        field.check(net.online.axes)
        measured = torch.cat([p.measured for p in field.panels.values()], dim=1)
        require((measured.sum(1) > 1).any(), 'field has no maskable measurements')
    scopes = [field.first.scope for field in fields]
    require(len(set(scopes)) == len(scopes) and {s.patient for s in scopes} == set(train_ids),
            'duplicate field or wrong training membership')

    def losses(indices, generator):
        return mean_losses([net.loss(fields[i], cfg, generator) for i in indices])

    return optimize(net, cfg, len(fields), losses, after_step=lambda: net.update_teacher(cfg.ema_decay), **options)
