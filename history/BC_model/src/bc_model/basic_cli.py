"""Standalone exploratory shared masked-reconstruction CLI; no clinical endpoints."""
import argparse
import io
from pathlib import Path
import zipfile
import numpy as np
import torch
from .basic_input import BasicReconstructor, load_basic, predict_with_mask, train_basic, inspect_basic_size, MAX_CELLS, MAX_BYTES
from .feature_registry import FeatureRegistry


def write_new(path, content):
    with Path(path).open('xb') as handle:
        handle.write(content)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    train = sub.add_parser('train')
    train.add_argument('input'); train.add_argument('output')
    train.add_argument('--extra-input', action='append', default=[], help='additional training record; repeatable')
    train.add_argument('--epochs', type=int, default=10)
    train.add_argument('--seed', type=int, default=0)
    pred = sub.add_parser('predict')
    pred.add_argument('input'); pred.add_argument('checkpoint'); pred.add_argument('output')
    pred.add_argument('--trust-checkpoint', action='store_true', help='explicitly accept checkpoint loading risk')
    args = p.parse_args(argv)
    buffer = io.BytesIO()
    if args.command == 'train':
        paths = [args.input] + args.extra_input
        if len(paths) > 32:
            raise ValueError('at most 32 training records are supported')
        records = []
        total = 0
        total_bytes = 0
        for path in paths:
            size = inspect_basic_size(path)
            with zipfile.ZipFile(path) as archive:
                size_bytes = sum(item.file_size for item in archive.infolist())
            if total + size > MAX_CELLS or total_bytes + size_bytes > MAX_BYTES:
                raise ValueError('combined training data exceeds size limits')
            records.append(load_basic(path))
            total += size
            total_bytes += size_bytes
        model, losses = train_basic(records, epochs=args.epochs, seed=args.seed)
        registry = model.registry
        payload = {'format': 'basic-reconstruction-v2', 'registry_keys': list(registry.keys),
                   'registry_reference': registry.reference_version, 'registry_sha256': registry.sha256,
                   'state_dict': model.state_dict(), 'losses': losses,
                   'status': 'exploratory_nonclinical_no_patient_leakage_claim'}
        torch.save(payload, buffer)
    else:
        data = load_basic(args.input)
        if not args.trust_checkpoint:
            raise ValueError('checkpoint loading requires explicit --trust-checkpoint')
        if not zipfile.is_zipfile(args.checkpoint):
            raise ValueError('only ZIP-format checkpoints are supported; legacy containers rejected')
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if checkpoint.get('format') != 'basic-reconstruction-v2':
            raise ValueError('unsupported checkpoint')
        registry = FeatureRegistry(tuple(checkpoint['registry_keys']), checkpoint['registry_reference'])
        if registry.sha256 != checkpoint['registry_sha256']:
            raise ValueError('checkpoint registry fingerprint mismatch')
        model = BasicReconstructor(registry)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        model.eval()
        values, supervised = predict_with_mask(model, data)
        ids = torch.tensor(registry.encode(data.feature_keys), dtype=torch.long)
        unit = {'cell': 0, 'spot': 1, 'roi': 2}[data.unit]
        np.savez_compressed(buffer, reconstruction=values, supervised_feature_mask=supervised,
                            target_counts=model.target_counts[unit].index_select(0, ids).numpy(),
                            visible_counts=model.visible_counts[unit].index_select(0, ids).numpy(),
                            feature_keys=np.array(data.feature_keys),
                            status=np.array('exploratory_nonclinical_not_patient_prediction'))
    write_new(args.output, buffer.getvalue())
    print('exploratory nonclinical output written; no patient leakage claim')


if __name__ == '__main__':
    main()
