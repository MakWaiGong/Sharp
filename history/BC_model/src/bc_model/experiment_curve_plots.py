"""Render caller-validated experiment aggregates without reading source data."""
import hashlib
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _num(x):
    return type(x) in (int, float) and math.isfinite(x)


def _count(x):
    return type(x) is int and x >= 0


def _slug(value):
    text = str(value)
    safe = re.sub(r'[^a-zA-Z0-9_-]+', '_', text).strip('_')[:40] or 'item'
    return safe + '_' + hashlib.sha256(text.encode()).hexdigest()[:12]


def render_curves(aggregate, output_dir, *, formats=('png', 'pdf', 'svg'), dpi=300):
    """Return {'figures': [{id, kind, dataset, endpoint, files}], 'skipped': [...]}.

    Input authenticity and binding are the caller's responsibility. Files are
    exclusively created; an existing target raises FileExistsError.
    """
    if not isinstance(aggregate, dict) or aggregate.get('schema_version') != 1 or not isinstance(aggregate.get('by_dataset'), dict):
        raise ValueError('invalid experiment aggregate schema')
    if not isinstance(formats, (tuple, list)) or not formats or any(x not in ('png', 'pdf', 'svg') for x in formats) or len(set(formats)) != len(formats):
        raise ValueError('formats must be distinct png, pdf or svg')
    if type(dpi) is not int or dpi <= 0:
        raise ValueError('dpi must be a positive integer')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {'figures': [], 'skipped': []}

    def skip(kind, dataset, endpoint, reason):
        result['skipped'].append(dict(kind=kind, dataset=dataset, endpoint=endpoint, reason=str(reason)))

    def save(fig, kind, dataset, endpoint, extra=''):
        ident = kind + '_' + _slug(dataset) + '_' + _slug(endpoint) + extra
        files = []
        try:
            for fmt in formats:
                path = out / (ident + '.' + fmt)
                with path.open('xb') as stream:
                    fig.savefig(stream, format=fmt, dpi=dpi, bbox_inches='tight')
                files.append(str(path))
            result['figures'].append(dict(id=ident, kind=kind, dataset=dataset, endpoint=endpoint, files=files))
        finally:
            plt.close(fig)

    def response(dataset, endpoint, item):
        for kind in ('roc', 'pr', 'calibration'):
            data = item.get(kind, {}) if isinstance(item, dict) else {}
            if not isinstance(data, dict) or data.get('status') != 'available':
                skip(kind, dataset, endpoint, data.get('status', 'missing curve') if isinstance(data, dict) else 'invalid curve')
                continue
            n = item.get('n')
            if not _count(n) or not n or not _count(item.get('positive')) or not _count(item.get('negative')) or item['positive'] + item['negative'] != n:
                skip(kind, dataset, endpoint, 'invalid response sample counts'); continue
            if kind in ('roc', 'pr'):
                xkey, ykey = ('fpr', 'tpr') if kind == 'roc' else ('recall', 'precision')
                points = data.get('points')
                if not item['positive'] or not item['negative'] or not isinstance(points, list) or len(points) < 2 or any(not isinstance(p, dict) or not _num(p.get(xkey)) or not _num(p.get(ykey)) or not 0 <= p[xkey] <= 1 or not 0 <= p[ykey] <= 1 for p in points) or any(a[xkey] > b[xkey] for a, b in zip(points, points[1:])):
                    skip(kind, dataset, endpoint, 'invalid discrete curve or classes'); continue
                fig, ax = plt.subplots(figsize=(6.5, 5))
                if kind == 'pr':
                    ax.step([p[xkey] for p in points], [p[ykey] for p in points], where='pre', marker='.', linewidth=1.5)
                else:
                    ax.plot([p[xkey] for p in points], [p[ykey] for p in points], marker='.', linewidth=1.5)
                ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=xkey.upper() if kind == 'roc' else 'Recall', ylabel=ykey.upper() if kind == 'roc' else 'Precision')
                if kind == 'pr' and _num(data.get('average_precision')):
                    ax.text(.03, .05, 'Non-interpolated AP = %.4g' % data['average_precision'], transform=ax.transAxes)
            else:
                bins, edges = data.get('bins'), data.get('edges')
                valid = isinstance(edges, list) and len(edges) >= 2 and all(_num(x) for x in edges) and edges[0] == 0 and edges[-1] == 1 and all(a < b for a,b in zip(edges,edges[1:])) and isinstance(bins, list) and len(bins) == len(edges)-1
                if valid:
                    for i,b in enumerate(bins):
                        valid = valid and isinstance(b, dict) and b.get('lower') == edges[i] and b.get('upper') == edges[i+1] and _count(b.get('n'))
                        if not valid: break
                        valid = valid and ((b['n'] == 0 and b.get('mean_probability') is None and b.get('observed_fraction') is None) or (b['n'] > 0 and all(_num(b.get(k)) and 0 <= b[k] <= 1 for k in ('mean_probability','observed_fraction')) and b['lower'] <= b['mean_probability'] <= b['upper']))
                    valid = valid and sum(b['n'] for b in bins) == n
                if not valid:
                    skip(kind, dataset, endpoint, 'invalid fixed bins or counts'); continue
                fig, ax = plt.subplots(figsize=(6.5, 5))
                ax.plot([0,1],[0,1], linestyle='--', color='0.7', label='Identity')
                for b in bins:
                    if b['n']:
                        ax.scatter(b['mean_probability'],b['observed_fraction'], color='#286090')
                        ax.annotate('n=%d' % b['n'], (b['mean_probability'], b['observed_fraction']), xytext=(5,5), textcoords='offset points')
                ax.set(xlim=(0,1), ylim=(0,1), xlabel='Mean predicted probability', ylabel='Observed fraction')
                fig.text(.12,.01,'Fixed bins: ' + ', '.join('%g–%g: n=%d' % (b['lower'],b['upper'],b['n']) for b in bins), fontsize=7)
            ax.set_title('%s | %s | %s\nn=%d (positive=%d, negative=%d)' % (dataset, endpoint, kind.upper(), n, item['positive'], item['negative']))
            save(fig, kind, dataset, endpoint)

    def survival(dataset, item):
        if not isinstance(item, dict):
            skip('km',dataset,None,'invalid survival entry'); return
        endpoint = item.get('endpoint'); index = item.get('bin_index')
        label = str(endpoint)
        if item.get('status') != 'available':
            skip('km',dataset,endpoint,item.get('status','missing KM')); return
        rule, groups = item.get('rule'), item.get('groups')
        if not isinstance(rule, dict) or not _num(rule.get('threshold')) or not 0 <= rule['threshold'] <= 1 or rule.get('bin_index') != index or rule.get('time_edges') != item.get('time_edges') or not isinstance(groups,dict) or set(groups) != {'low','high'}:
            skip('km',dataset,endpoint,'invalid fixed risk rule or groups'); return
        if not _count(item.get('n')) or any(not isinstance(g,dict) or not _count(g.get('n')) or not g['n'] or not isinstance(g.get('points'),list) or not g['points'] for g in groups.values()) or sum(g['n'] for g in groups.values()) != item['n']:
            skip('km',dataset,endpoint,'invalid or empty risk group'); return
        for g in groups.values():
            previous = -1
            remaining = g['n']
            prior_survival = 1.0
            for p in g['points']:
                if not isinstance(p,dict) or not _num(p.get('time')) or p['time'] < 0 or p['time'] <= previous or not all(_count(p.get(k)) for k in ('at_risk','events','censored')) or p['at_risk'] != remaining or p['events'] + p['censored'] < 1 or p['events'] + p['censored'] > remaining or not _num(p.get('survival')) or not 0 <= p['survival'] <= prior_survival:
                    skip('km',dataset,endpoint,'invalid KM point or risk counts'); return
                previous = p['time']; remaining -= p['events'] + p['censored']; prior_survival = p['survival']
            if remaining != 0:
                skip('km',dataset,endpoint,'incomplete KM risk table'); return
        fig, (ax, table) = plt.subplots(2,1,figsize=(8,6.8),gridspec_kw={'height_ratios':[3,2]})
        for name,color in [('low','#286090'),('high','#bd4b36')]:
            g=groups[name]; pts=g['points']
            ax.step([0]+[p['time'] for p in pts], [1]+[p['survival'] for p in pts], where='post', label='%s (n=%d)' % (name,g['n']), color=color)
            cens=[p for p in pts if p['censored']]
            ax.scatter([p['time'] for p in cens],[p['survival'] for p in cens], marker='+', s=70, color=color)
            table.text(0, .92 if name == 'low' else .45, name + ': ' + '; '.join('t=%g: risk=%d, event=%d, censored=%d' % (p['time'],p['at_risk'],p['events'],p['censored']) for p in pts), transform=table.transAxes, fontsize=7, va='top', wrap=True, color=color)
        ax.set(ylim=(0,1.02), xlabel='Time (unit not specified)', ylabel='Survival probability')
        ax.set_title('%s | %s | bin %s | KM' % (dataset,label,index)); ax.legend()
        table.axis('off'); table.text(0,.03,'+ = censoring; at risk immediately before time. Descriptive, not causal.\nThreshold %s; event definition: see frozen configuration' % rule['threshold'],transform=table.transAxes,fontsize=7,wrap=True)
        save(fig,'km',dataset,endpoint,'_bin_'+_slug(index)+'_'+_slug(item.get('time_edges')))

    def patient_moments(dataset, controls):
        # These are scalar errors of supervised moments, not full-distribution errors.
        for moment in ('mean', 'variance'):
            entry = controls.get(moment, {}) if isinstance(controls, dict) else {}
            label = 'expression_' + moment
            if not isinstance(entry, dict) or entry.get('status') != 'available':
                skip('no_change', dataset, label, 'no evaluable patients for this moment')
                continue
            metrics = entry.get('metrics')
            keys = ('patients_evaluable','patients_total','samples_evaluable','samples_total')
            if (not all(_count(entry.get(k)) for k in keys)
                    or not 0 < entry['patients_evaluable'] <= entry['patients_total'] <= entry['samples_total']
                    or not entry['patients_evaluable'] <= entry['samples_evaluable'] <= entry['samples_total']
                    or not isinstance(metrics, dict) or set(metrics) != {'mae','mse'}
                    or not all(isinstance(v, dict) and all(_num(v.get(k)) and v[k] >= 0 for k in ('model','no_change'))
                               for v in metrics.values())):
                skip('no_change', dataset, label, 'invalid patient moment errors or counts')
                continue
            fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.5))
            for ax, k in zip(axes, ('mae', 'mse')):
                ax.bar(['Model','No change'], [metrics[k]['model'],metrics[k]['no_change']], color=['#286090','#81939D'])
                ax.set_ylabel(k.upper()+' (lower is better)')
                ax.set_ylim(bottom=0)
            fig.suptitle(f"{dataset} | Expression {moment} | patients {entry['patients_evaluable']}/{entry['patients_total']}")
            fig.text(.5,.02,'Equal patient weight; matched feature masks. Not a distribution or spatial endpoint.',ha='center',fontsize=8)
            fig.tight_layout(rect=(0,.06,1,.92))
            save(fig,'no_change',dataset,label)

    for dataset, data in aggregate['by_dataset'].items():
        if not isinstance(dataset,str) or not isinstance(data,dict):
            skip('dataset',str(dataset),None,'invalid dataset'); continue
        responses = data.get('response_by_endpoint')
        if not isinstance(responses,dict) or not responses:
            for kind in ('roc','pr','calibration'): skip(kind,dataset,None,data.get('response_status','missing response endpoints'))
        else:
            for endpoint,item in responses.items(): response(dataset,endpoint,item)
        km = data.get('survival_by_endpoint_bin')
        if not isinstance(km,list) or not km: skip('km',dataset,None,data.get('survival_status','missing survival endpoints'))
        else:
            for item in km: survival(dataset,item)
        if 'patient_moment_controls' in data:
            patient_moments(dataset, data['patient_moment_controls'])
        comparisons = data.get('matched_no_change')
        if not isinstance(comparisons,dict) or not comparisons:
            skip('no_change',dataset,None,'missing matched comparison'); continue
        for name,item in comparisons.items():
            if not isinstance(item,dict) or item.get('status') != 'available':
                skip('no_change',dataset,name,item.get('status','missing comparison') if isinstance(item,dict) else 'invalid comparison'); continue
            metrics=item.get('metrics')
            if not _count(item.get('samples_evaluable')) or not item['samples_evaluable'] or not _count(item.get('patients_evaluable')) or not item['patients_evaluable'] or not _count(item.get('samples_total')) or item['samples_evaluable'] > item['samples_total'] or not isinstance(metrics,dict) or not metrics or any(not isinstance(v,dict) or not all(_num(v.get(k)) and v[k] >= 0 for k in ('model','no_change')) for v in metrics.values()) or item.get('aggregation') != 'equal matched sample weight; same feature mask':
                skip('no_change',dataset,name,'invalid matched comparison or counts'); continue
            fig,ax=plt.subplots(figsize=(7,4.8)); names=list(metrics); pos=list(range(len(names)))
            ax.scatter([metrics[k]['model'] for k in names],pos,label='Model',marker='o'); ax.scatter([metrics[k]['no_change'] for k in names],pos,label='No change',marker='x')
            ax.set_yticks(pos,labels=names); ax.set_xlabel('Reported error (lower is better)'); ax.legend()
            ax.set_title('%s | %s\nmatched samples=%d/%d; patients=%d' % (dataset,name,item['samples_evaluable'],item['samples_total'],item['patients_evaluable']))
            fig.text(.12,.01,'Equal matched sample weight; same feature mask. Descriptive, not causal.',fontsize=7)
            save(fig,'no_change',dataset,name)
    return result
