"""CLI for nonclinical virtual-tissue training and trusted prediction."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from .virtual_training import run_demo, run_fit


def _parse_edges(tokens):
    if tokens is None:
        return None
    result = []
    for token in tokens:
        pieces = token.split(',')
        if any(not value.strip() for value in pieces):
            raise ValueError('survival edges must be numbers separated by commas or spaces')
        result.extend(float(value) for value in pieces)
    return result


def _parse_response_thresholds(tokens):
    if tokens is None:
        return None
    thresholds = {}
    for token in tokens:
        endpoint_text, separator, value_text = token.partition('=')
        endpoint_text, value_text = endpoint_text.strip(), value_text.strip()
        if (not separator or '=' in value_text or not endpoint_text.isascii() or
                not endpoint_text.isdigit() or len(endpoint_text) > 8 or not value_text):
            raise ValueError('response thresholds must use ENDPOINT_ID=PROBABILITY')
        endpoint = int(endpoint_text)
        if endpoint in thresholds:
            raise ValueError('duplicate response threshold endpoint ID')
        try:
            thresholds[endpoint] = float(value_text)
        except ValueError as exc:
            raise ValueError('response threshold must be a finite probability in [0,1]') from exc
    return thresholds


def _figure_options(args):
    """Validate figure controls before creating any training/prediction output."""
    from .publication_plots import _options
    formats = _options(args.figure_formats, args.figure_dpi, args.figure_style)
    if args.command == 'predict' and (args.figure_max_features < 0 or args.figure_max_gene_sets < 0):
        raise ValueError('figure map limits must be nonnegative')
    return {'formats': formats, 'dpi': args.figure_dpi, 'style': args.figure_style,
            'synthetic': args.figure_synthetic}


def _render_figures(args, options, report=None):
    from .publication_plots import (generate_training_figures, generate_publication_figures,
                                    generate_evaluation_figures)
    if args.command in ('demo', 'fit'):
        manifest = generate_training_figures(args.output, **options)
    elif args.command == 'predict':
        manifest = generate_publication_figures(args.output, max_features=args.figure_max_features,
            max_gene_sets=args.figure_max_gene_sets, **options)
    else:
        context = {} if args.curve_config is None else {
            'manifest_path': args.manifest, 'registry_path': args.registry,
            'curve_config_path': args.curve_config, 'expected_split': args.split,
            'expected_report_sha256': hashlib.sha256(
                (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')).hexdigest()}
        manifest = generate_evaluation_figures(args.prediction_dir, args.output, **context, **options)
    figures, skipped = manifest['figures'], manifest['skipped']
    return {'report_digest_origin': 'same-process evaluation result; not an independent attestation' if args.command == 'evaluate' and args.curve_config is not None else None,
            'status': 'generated' if figures else 'no_evaluable_figures',
            'manifest': str(Path(manifest['output_directory']) / 'manifest.json'),
            'figures': len(figures), 'skipped': len(skipped), 'formats': manifest['formats']}


def build_parser():
    parser = argparse.ArgumentParser(description='Virtual tissue research training — NOT CLINICAL')
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('demo', help='SYNTHETIC, NOT CLINICAL demonstration')
    demo.add_argument('--output', required=True, help='new output directory; parent must exist')
    demo.add_argument('--steps', type=int, default=3)
    demo.add_argument('--seed', type=int, default=7)
    fit = sub.add_parser('fit', help='train on the manifest train split only; NOT CLINICAL')
    fit.add_argument('--manifest', required=True)
    fit.add_argument('--registry', required=True)
    fit.add_argument('--config', required=True)
    fit.add_argument('--drug-vocabulary', help='exact frozen single-drug vocabulary JSON for reviewed regimen mode')
    fit.add_argument('--output', required=True, help='new output directory; parent must exist')
    fit.add_argument('--validation-config', help='explicit JSON validation selection configuration')
    fit.add_argument('--device', default='cuda:0', help='cuda:0 (default), explicit cuda:N, or cpu; no fallback')
    fit.add_argument('--epochs', type=int, default=1)
    fit.add_argument('--seed', type=int, default=7)
    fit.add_argument('--survival-edges', nargs='+', help='explicit edges, e.g. 0 6 12 or 0,6,12')
    fit.add_argument('--n-ecm-features', type=int, default=0)
    fit.add_argument('--allow-cell-geometry', action='store_true',
                     help='allow geometry only for blocks explicitly declared cell-level')
    predict = sub.add_parser('predict', help='predict from one declared baseline split; NOT CLINICAL')
    predict.add_argument('--checkpoint', required=True, help='trusted checkpoint created by this pipeline')
    predict.add_argument('--manifest', required=True)
    predict.add_argument('--registry', required=True)
    predict.add_argument('--drug-vocabulary', help='exact frozen single-drug vocabulary required by drug checkpoints')
    predict.add_argument('--output', required=True, help='new output directory; parent must exist')
    predict.add_argument('--split', required=True, choices=['train', 'validation', 'test'])
    predict.add_argument('--analysis-spec', help='optional JSON of caller-supplied gene sets and LR pairs')
    predict.add_argument('--trust-checkpoint', action='store_true',
                         help='explicitly trust this checkpoint; never load unknown .pt files')
    evaluate = sub.add_parser('evaluate', help='evaluate existing predictions against held-out labels; NOT CLINICAL')
    evaluate.add_argument('--prediction-dir', required=True, help='existing output of the predict command')
    evaluate.add_argument('--manifest', required=True)
    evaluate.add_argument('--registry', required=True)
    evaluate.add_argument('--checkpoint', help='original trusted checkpoint, required for drug-regimen evaluation')
    evaluate.add_argument('--drug-vocabulary', help='exact vocabulary file, required for drug-regimen evaluation')
    evaluate.add_argument('--trust-checkpoint', action='store_true', help='explicitly accept checkpoint loading risk')
    evaluate.add_argument('--output', required=True, help='new evaluation directory; parent must exist')
    evaluate.add_argument('--split', required=True, choices=['train', 'validation', 'test'])
    evaluate.add_argument('--curve-config', help='caller-frozen aggregate curve configuration JSON')
    evaluate.add_argument('--response-threshold', action='append', metavar='ENDPOINT_ID=PROBABILITY',
                          help='repeat for each endpoint; caller-prespecified threshold in [0,1], '
                               'positive when probability >= threshold; never fitted here')
    for command in (demo, fit, predict, evaluate):
        command.add_argument('--no-publication-figures', action='store_true',
                             help='disable automatic publication-style figures for this command')
        command.add_argument('--figure-formats', default='png,pdf,svg',
                             help='comma-separated png,pdf,svg; default: png,pdf,svg')
        command.add_argument('--figure-dpi', type=int, default=300,
                             help='raster resolution (72–1200); default: 300')
        command.add_argument('--figure-style', choices=['clean', 'compact', 'presentation'], default='clean')
        command.add_argument('--figure-synthetic', action='store_true',
                             help='mark this figure set as SYNTHETIC (never removes a source marker)')
    predict.add_argument('--figure-max-features', type=int, default=3,
                         help='maximum features drawn per sample/group; 0 disables feature maps')
    predict.add_argument('--figure-max-gene-sets', type=int, default=6,
                         help='maximum report-supported programs drawn per sample/group; 0 disables program maps')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    notice = 'SYNTHETIC — NOT CLINICAL' if args.command == 'demo' else 'RESEARCH ONLY — NOT CLINICAL'
    try:
        figure_options = None if args.no_publication_figures else _figure_options(args)
        if args.command == 'demo':
            result = run_demo(args.output, steps=args.steps, seed=args.seed)
        elif args.command == 'fit':
            result = run_fit(args.manifest, args.registry, args.config, args.output,
                epochs=args.epochs, seed=args.seed, survival_edges=_parse_edges(args.survival_edges),
                n_ecm_features=args.n_ecm_features, allow_cell_geometry=args.allow_cell_geometry,
                validation_config_path=args.validation_config, drug_vocabulary_path=args.drug_vocabulary, device=args.device)
        elif args.command == 'predict':
            from .virtual_predict import run_predict
            result = run_predict(args.checkpoint, args.manifest, args.registry, args.output,
                split=args.split, trust_checkpoint=args.trust_checkpoint, analysis_spec=args.analysis_spec,
                drug_vocabulary_path=args.drug_vocabulary)
        else:
            from .virtual_evaluate import run_evaluate
            evaluate_kwargs = {'split': args.split}
            if args.checkpoint is not None:
                evaluate_kwargs['checkpoint_path'] = args.checkpoint
            if args.drug_vocabulary is not None:
                evaluate_kwargs['drug_vocabulary_path'] = args.drug_vocabulary
            if args.trust_checkpoint:
                evaluate_kwargs['trust_checkpoint'] = True
            if args.response_threshold is not None:
                evaluate_kwargs['response_thresholds'] = _parse_response_thresholds(args.response_threshold)
            if args.curve_config is not None:
                evaluate_kwargs['curve_config_path'] = args.curve_config
            report = run_evaluate(args.prediction_dir, args.manifest, args.registry, args.output, **evaluate_kwargs)
            result = {'output': str(args.output), 'split': report['split'],
                      'validation_status': report['validation_status'], 'counts': report['counts'],
                      'response_status': report['response']['status'], 'survival_status': report['survival']['status']}
        if figure_options is not None:
            try:
                result['publication_figures'] = _render_figures(args, figure_options, report if args.command == 'evaluate' else None)
            except (ValueError, TypeError, OSError, RuntimeError, FloatingPointError, ImportError) as exc:
                raise RuntimeError(f'{args.command} results were saved to {args.output}, but figure generation failed; '
                                   f'plot them separately into a new directory: {exc}') from exc
    except (ValueError, TypeError, OSError, RuntimeError, FloatingPointError, ImportError) as exc:
        print(f'{notice}: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    print(notice + ': ' + json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
