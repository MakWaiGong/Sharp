"""Public study metadata and narrowly scoped, pinned input views."""
import csv
import hashlib
import io
import json

from .local import check, fingerprint, grants, mapping, numeric, parse, read, root, token


PUBLIC = ("dataset_id", "scope", "title", "tags", "species", "platform", "accessions",
          "status", "training_approved", "raw_files", "processed_files")
VIEW_KEYS = ("dataset_id", "version", "task", "method")


def catalog(config):
    base = root(config, "data_root") / "manifests"
    pin = fingerprint(config.get("catalog_sha256"))
    header = parse(read(base / "catalog.json", pin))
    check(isinstance(header, dict) and header.keys() == {"schema", "version", "snapshot_at", "files"}
          and type(header["schema"]) is int and header["schema"] == 1, "unsupported catalog")
    files = header["files"]
    check(isinstance(files, dict) and files.keys() == {"datasets.tsv", "sources.tsv", "files.tsv"},
          "unexpected catalog fields")
    for value in files.values():
        fingerprint(value)
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    version = "v1-" + hashlib.sha256(encoded).hexdigest()[:16]
    check(version == header["version"], "invalid catalog version")
    # Only the public study index is needed; never enumerate patient file names.
    raw = read(base / "datasets.tsv", files["datasets.tsv"]).decode("utf-8")
    rows = csv.DictReader(io.StringIO(raw), delimiter="\t", strict=True)
    names = rows.fieldnames or []
    check(len(names) == len(set(names)) and set(PUBLIC) <= set(names), "invalid study columns")
    index = {}
    for row in rows:
        key = token(row["dataset_id"])
        check(key not in index and None not in row and None not in row.values(), "invalid study row")
        entry = {k: row[k] for k in PUBLIC}
        for field in ("raw_files", "processed_files"):
            check(entry[field].isdecimal(), "invalid file count")
            entry[field] = int(entry[field])
        index[key] = entry
    check(index, "empty catalog")
    return version, index


def approved_view(config, record, version, task, method):
    dataset = record["dataset_id"]
    key = (dataset, version, token(task), token(method))
    check(record["scope"] != "restricted" and record["status"] == "verified"
          and record["training_approved"] == "yes", "dataset not approved for model input")
    allowed = grants(config, "views", VIEW_KEYS)
    check(key in allowed, "no grant for this task and method")
    protocol = read(root(config, "benchmark_root") / "forecasting" / (task + ".yaml"))
    spec = mapping(protocol)
    check(spec.get("status") == "approved" and spec.get("id") == task
          and spec.get("unit") == "patient" and spec.get("metric") == "patient_mae"
          and spec.get("cohort_version") == version and spec.get("input_phase") == "baseline"
          and spec.get("target_phase") == "early_on_treatment"
          and all(spec.get(k) for k in ("phenotype_rules", "budget", "failure_rule")),
          "protocol not approved or incompatible")
    features = spec.get("allowed_features")
    check(isinstance(features, list) and features and len({token(k).casefold() for k in features}) == len(features),
          "expected a nonempty feature allowlist")
    forbidden = {token(spec.get("target")).casefold(), "target", "truth", "label", "outcome"}
    check(not forbidden.intersection(f.casefold() for f in features), "target cannot be an input")
    split = token(spec.get("split_version"))
    context = dict(zip(VIEW_KEYS, key))
    context.update(split_version=split, protocol_sha256=hashlib.sha256(protocol).hexdigest())
    file = root(config, "data_root").joinpath("targets", *key, "inputs.json")
    obj = parse(read(file, allowed[key]))
    check(isinstance(obj, dict) and obj.keys() == context.keys() | {"schema", "rows"}
          and type(obj["schema"]) is int and obj["schema"] == 1
          and all(obj[k] == v for k, v in context.items()), "input binding mismatch")
    rows = obj["rows"]
    check(isinstance(rows, list) and rows, "missing input rows")
    patients = set()
    for row in rows:
        check(isinstance(row, dict) and row.keys() == {"patient", "fold", "features"}, "unexpected input fields")
        patient = token(row["patient"])
        token(row["fold"])
        check(patient not in patients, "duplicate patient")
        patients.add(patient)
        values = row["features"]
        check(isinstance(values, dict) and values.keys() == set(features)
              and all(v is None or numeric(v) for v in values.values()), "invalid or unauthorized feature")
    return {**obj, "view_sha256": allowed[key], "target_phase": spec["target_phase"], "target": spec["target"]}
