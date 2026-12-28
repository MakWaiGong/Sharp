"""TME_Lab local Python API and JSON CLI. No network or model imports."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

from data_pipeline.catalog import approved_view, catalog
from data_pipeline.local import check, fingerprint, grants, mapping, parse, read, regular, root, token
from data_pipeline.registry import Data, discover
from experiments.planning import preview
from experiments.submission import align, publish


class Tasks:
    """Scheduler-side helpers. A preview is not a model input or a grant."""
    preview = staticmethod(preview)

    def __init__(self, lab):
        self.inputs = lab.inputs


class Runs:
    def __init__(self, lab):
        self.submit = lab.submit


class Weights:
    def __init__(self, lab):
        self.resolve = lab.weight


class Lab:
    def __init__(self, config=None):
        self._config = Path(config or os.environ.get("TME_LAB_CONFIG") or "configs/paths.local.yaml").absolute()
        self.data = Data(self._settings)
        self.tasks = Tasks(self)
        self.runs = Runs(self)
        self.weights = Weights(self)

    def _settings(self):
        # Re-read on every operation: a revoked grant must not survive a cached client.
        return mapping(read(self._config, limit=1024 * 1024))

    def list(self, *, scope=None, search=""):
        return discover(*catalog(self._settings()), scope=scope, search=search)

    @staticmethod
    def _study(settings, dataset_id, version):
        actual, studies = catalog(settings)
        check(actual == version, "catalog version mismatch")
        check(token(dataset_id) in studies, "unknown dataset")
        return studies[dataset_id]

    def show(self, dataset_id, *, version):
        record = self._study(self._settings(), dataset_id, version)
        return {"version": version, **record}

    def inputs(self, dataset_id, *, version, task, method):
        settings = self._settings()
        record = self._study(settings, dataset_id, version)
        return approved_view(settings, record, version, task, method)

    def submit(self, dataset_id, *, version, task, method, run_id, predictions):
        settings = self._settings()
        record = self._study(settings, dataset_id, version)
        view = approved_view(settings, record, version, task, method)
        patients = {r["patient"]: r["fold"] for r in view.pop("rows")}
        if isinstance(predictions, (str, Path)):
            predictions = parse(read(Path(predictions).absolute()))
        check(isinstance(predictions, dict) and predictions.keys() == {
            "view_sha256", "code_sha256", "config_sha256", "rows"
        }, "expected view, code and config digests plus rows")
        check(predictions["view_sha256"] == view["view_sha256"], "predictions bound to different input")
        rows = align(predictions["rows"], patients)
        view.update(code_sha256=fingerprint(predictions["code_sha256"]),
                    config_sha256=fingerprint(predictions["config_sha256"]),
                    catalog_sha256=settings["catalog_sha256"])
        out = root(settings, "run_root")
        data = root(settings, "data_root")
        check(not (out.is_relative_to(data) or data.is_relative_to(out)), "run and data roots overlap")
        if settings.get("weights_root"):
            weights = root(settings, "weights_root")
            check(not (out.is_relative_to(weights) or weights.is_relative_to(out)), "run and weights roots overlap")
        return publish(out, run_id, view, rows)

    def weight(self, weight_id, *, version):
        settings = self._settings()
        pins = grants(settings, "weights", ("weight_id", "version"))
        key = token(weight_id), token(version)
        check(key in pins, "unregistered weight version")
        path = root(settings, "weights_root").joinpath(*key, "weights.safetensors")
        h = hashlib.sha256()
        with regular(path) as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
            check(f.tell() > 0 and os.path.samestat(os.fstat(f.fileno()), path.lstat())
                  and h.hexdigest() == pins[key], "weight identity mismatch")
        return {"weight_id": weight_id, "version": version, "sha256": pins[key], "path": str(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="trusted local configuration (default: configs/paths.local.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="search study metadata")
    listing.add_argument("--scope")
    listing.add_argument("--search", default="")
    sub.add_parser('layout', help='read-only root and catalog status, not a complete integrity audit')
    download = sub.add_parser('prepare-download', help='prepare a download folder and log; no transfer or import')
    download.add_argument('batch', help='batch name, e.g. 20261228_batch01')
    browse = sub.add_parser('search', help='search study metadata and pinned aliases')
    browse.add_argument('--scope')
    browse.add_argument('--platform')
    browse.add_argument('--search', default='')
    detail = sub.add_parser('describe', help='describe a study or pinned alias, never an input grant')
    detail.add_argument('dataset_id')
    detail.add_argument('--version', required=True)
    for name, help_text in [("show", "inspect a study"), ("inputs", "read an authorized input view"),
                            ("submit", "reserve a new run and submit predictions"),
                            ("weight", "verify and locate a pinned weight")]:
        action = sub.add_parser(name, help=help_text)
        action.add_argument("weight_id" if name == "weight" else "dataset_id")
        action.add_argument("--version", required=True)
        if name in ("inputs", "submit"):
            action.add_argument("--task", required=True)
            action.add_argument("--method", required=True)
        if name == "submit":
            action.add_argument("--run-id", required=True)
            action.add_argument("--predictions", required=True, type=Path)
    args = vars(parser.parse_args(argv))
    lab = Lab(args.pop("config"))
    try:
        command = args.pop('command')
        if command == 'layout':
            response = lab.data.status()
        elif command == 'prepare-download':
            response = lab.data.prepare_download(**args)
        elif command in ('search', 'describe'):
            response = getattr(lab.data, command)(**args)
        else:
            response = getattr(lab, command)(**args)
        print(json.dumps(response, allow_nan=False, ensure_ascii=False))
    except (ValueError, OSError, RuntimeError, OverflowError, csv.Error) as exc:
        # Avoid echoing patient rows, private paths or YAML parser excerpts.
        message = str(exc) if type(exc) is ValueError else "invalid document or unavailable local resource"
        print(json.dumps({"error": message}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
