"""Strict, bounded JSON/NPZ reader for virtual-tissue research records.

This reader validates declarations and array structure, not clinical truth. The
caller is responsible for independently verifying patient/sample identities,
treatment timing and phase, clinical-label joins, the origin and leakage-free
construction of ``u`` and ``pi_prior``, canonicalization, train-only registry
construction, and real physical ECM registration. A registry hash is not a
signature or proof of those claims. No drug, label, coordinates, or registration
is inferred. Only caller-declared baseline data are put in an ObservationBlock;
post-treatment observations, ECM, response and survival stay separate.

Minimal directly runnable example (paths are relative to the manifest):

>>> import json, tempfile
>>> from pathlib import Path
>>> import numpy as np
>>> from bc_model.feature_registry import FeatureRegistry
>>> from bc_model.schemas import ModelConfig
>>> with tempfile.TemporaryDirectory() as d:
...     p = Path(d)
...     reg = FeatureRegistry.from_training_keys(['RNA:A', 'RNA:B'], 'ref-v1')
...     cfg = ModelConfig(n_features=reg.n_features, feature_registry_sha256=reg.sha256)
...     np.savez(p / 'base.npz', x=np.array([[1., 2.]], dtype=np.float32),
...              feature_keys=np.array(['RNA:B', 'RNA:A']), feature_mask=np.array([True, True]))
...     manifest = {'records': [{'patient_id': 'p1', 'sample_id': 's1', 'split': 'train',
...                 'baseline': {'path': 'base.npz', 'input_phase': 'baseline', 'unit': 'cell'},
...                 'endpoint_id': 0, 'provenance': {'source': 'caller declaration'}}]}
...     _ = (p / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
...     rec = load_virtual_manifest(p / 'manifest.json', reg, cfg, split='train')[0]
...     assert rec.baseline.feature_ids.tolist() == [1, 0] and rec.followup is None

Document fields: root ``records`` is a nonempty array; optional root
``cell_type_names`` is a unique, fixed training vocabulary of exactly
config.n_cell_types names. Optional root ``condition_names`` and
``response_endpoint_names`` are fixed, ordered vocabularies of exactly
config.n_conditions and config.n_response_endpoints unique names respectively;
null or omission means no vocabulary is supplied. They are copied to each
baseline's metadata when provided, never fitted from any split. Their mapping
and train-only provenance are caller declarations, not established by this
reader. The same provenance caveat applies to cell_type_names. Each record requires
``patient_id``, ``sample_id``, ``split`` (train/validation/test), ``baseline``
and an explicit nonnegative ``endpoint_id`` in the configured vocabulary.
Optional dataset_id identifies the source; omission uses __legacy__.
Patient and sample IDs are globally assigned upstream, not automatically
namespaced or deduplicated. Shared patient IDs assert identity across datasets;
this reader does not independently verify identities or deduplication.
Optional fields: ``post``, ``condition_id`` (default -1, unknown),
``transition_mode`` (default disabled), ``horizon_known`` (default false),
``horizon`` (default 0), ``response`` (null or numeric 0/1), ``survival``
(null, one {endpoint: nonempty string or nonnegative integer, time: finite
nonnegative number, event: bool or integer 0/1}, or a nonempty list of such
objects with unique endpoints), ``provenance`` (object), ``ecm`` and ``post_ecm``.
Survival dict/list shape and list order are preserved; patient-level comparison
is endpoint-based and order-independent. Each baseline/post declaration requires path, input_phase and unit
(cell or spot); post also requires its own distinct sample_id. Baseline may
specify assay_id, unit_id, modality, pi_source, pi_kind and provenance; omitted
assay_id/unit_id use the existing ObservationBlock default 0, not a derived
mapping. Correct vocabulary meanings remain the caller's responsibility.
ECM requires path, input_phase='baseline', patient_id, anchor_sample_id,
source_sample_id, channel_names (an explicit training vocabulary in order),
and registration_declared: bool; provenance is optional. Patient and anchor
IDs must match the record. Every declared ECM panel must use the same channel
order, including held-out declarations; panels must be mapped upstream to the
training vocabulary and missing channels masked, not appended from held-out
records. If registration is false all anchor_indices must be -1; if true,
baseline positions and in-range anchors in the same group are required. All
identity, phase, channel and registration metadata are caller declarations,
not independent verification. Optional post_ecm is a separate supervision
object requiring path, input_phase='post', patient_id, source_sample_id,
channel_names, registration_declared and provenance; an optional boolean
physical_group_correspondence_declared can be supplied. Its named panel may
differ; NPZ names must exactly match its own declared order. The declaration
never certifies provenance or registration and is not a forward input.

NPZ names are explicit: baseline x, feature_keys, feature_mask and optional
pos, group_ids, pi_prior, pi_valid, u; post x, feature_keys, feature_mask and
optional pos, group_ids; both can have unique Unicode unit_ids. Post may include
cell_type_ids [M] and optional cell_type_valid [M]; these require unit='cell'
and the root training vocabulary. Without cell_type_valid all IDs are valid;
invalid masked IDs may use placeholders. Baseline ECM supplies values, mask,
positions, group_ids, anchor_indices, channel_names; post ECM supplies only
values, mask, channel_names and optional group_ids. Optional
post booleans paired_unit_correspondence_declared, same_physical_roi_declared,
coordinates_registered_declared, physical_group_correspondence_declared are
caller assertions; none is inferred or independently verified. Feature/channel
names and unit IDs are Unicode arrays, not pickle objects. Masks are boolean or
integer 0/1. Numeric tensors are float32; measured values must remain finite
after conversion and masked NaNs are preserved. Bounds are module constants.
All record declarations are validated before filtering; only selected-split
NPZ contents are opened/validated. With include_followup=False, post and
post_ecm NPZs are never opened even in the selected split; followup fields are
None. Unknown JSON/NPZ fields are rejected.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import unicodedata
import zipfile

import numpy as np
import torch

from .feature_registry import FeatureRegistry
from .schemas import ModelConfig, ObservationBlock
from .drug_encoding import normalize_regimen, regimen_declaration_key

__all__ = ["VirtualRecord", "load_virtual_manifest"]

# These caps bound individual inputs, not cumulative work across a huge manifest.
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_RECORDS = 10_000
MAX_OBS = 100_000
MAX_FEATURES = 16_384
MAX_CHANNELS = 4_096
MAX_VALUES = 16_000_000
MAX_NPZ_BYTES = 256 * 1024 * 1024
MAX_NPZ_MEMBERS = 10
MAX_TEXT_LENGTH = 1_024
LEGACY_DATASET_ID = "__legacy__"


@dataclass
class VirtualRecord:
    patient_id: str
    sample_id: str
    split: str
    baseline: ObservationBlock
    followup: dict | None = None
    ecm: dict | None = None
    response: float | None = None
    survival: dict | list[dict] | None = None
    provenance: dict = field(default_factory=dict)
    ecm_followup: dict | None = None
    dataset_id: str = LEGACY_DATASET_ID


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"nonfinite JSON constant: {value}")


def _finite_json_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"nonfinite JSON number: {value}")
    return result


def _object(value, name, allowed, required=()):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    missing, extra = set(required) - value.keys(), value.keys() - set(allowed)
    if missing or extra:
        raise ValueError(f"{name}: missing fields {sorted(missing)}, unknown fields {sorted(extra)}")
    return value


def _id(value, name):
    if not isinstance(value, str) or not value or value.strip() != value or len(value) > MAX_TEXT_LENGTH:
        raise ValueError(f"{name} must be a nonempty, trimmed identifier")
    if any(unicodedata.category(ch).startswith("C") for ch in value):
        raise ValueError(f"{name} contains a control character")
    if value.casefold() in {"nan", "none", "na", "n/a", "n.a.", "null", "<na>", "unknown", "unk", "unavailable",
                            "missing", "unassigned", "not available", "not applicable", "patient", "sample",
                            "placeholder", "tbd", "-", "?", "未知", "未填写"}:
        raise ValueError(f"{name} must not be a placeholder")
    return value


def _text(value, name):
    if not isinstance(value, str) or not value or value.strip() != value or len(value) > MAX_TEXT_LENGTH:
        raise ValueError(f"{name} must be a nonempty, trimmed string")
    if any(unicodedata.category(ch).startswith("C") for ch in value):
        raise ValueError(f"{name} contains a control character")
    return value


def _integer(value, name, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"{name} must be an integer" + (f" >= {minimum}" if minimum is not None else ""))
    return value


def _number(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f"{name} must be finite" + (f" and >= {minimum}" if minimum is not None else ""))
    return result


def _provenance(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _path(value, parent, name):
    value = _text(value, name)
    path = Path(value)
    return (path if path.is_absolute() else parent / path).resolve()


def _preflight_member(zf, info):
    """Inspect NPY headers before NumPy can allocate an attacker-sized array."""
    if info.file_size > MAX_NPZ_BYTES:
        raise ValueError("NPZ member exceeds byte limit")
    with zf.open(info) as member:
        version = np.lib.format.read_magic(member)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(member, max_header_size=10_000)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(member, max_header_size=10_000)
        else:
            raise ValueError(f"unsupported NPY header version {version}")
        dtype = np.dtype(dtype)
        if dtype.hasobject or dtype.kind not in "bfiuU" or not shape or len(shape) > 2:
            raise ValueError("NPZ members must be nonempty one- or two-dimensional numeric/Unicode arrays")
        if any(type(n) is not int or n <= 0 or n > MAX_OBS for n in shape):
            raise ValueError("NPZ array dimensions outside bounds")
        count = math.prod(shape)
        if count > MAX_VALUES or count * dtype.itemsize > MAX_NPZ_BYTES:
            raise ValueError("NPZ array exceeds element or byte limit")
        if dtype.kind == "U" and dtype.itemsize > 4 * MAX_TEXT_LENGTH:
            raise ValueError("NPZ Unicode element exceeds length limit")
        if info.file_size - member.tell() != count * dtype.itemsize:
            raise ValueError("NPY payload size does not match its header")


def _npz(path, required, optional=()):
    allowed = set(required) | set(optional)
    with path.open("rb") as handle:
        if path.stat().st_size > MAX_NPZ_BYTES:
            raise ValueError("NPZ archive exceeds byte limit")
        try:
            with zipfile.ZipFile(handle) as archive:
                infos = archive.infolist()
                names = [info.filename for info in infos]
                if len(infos) > MAX_NPZ_MEMBERS or len(names) != len(set(names)):
                    raise ValueError("too many or duplicate NPZ members")
                if sum(info.file_size for info in infos) > MAX_NPZ_BYTES:
                    raise ValueError("uncompressed NPZ exceeds byte limit")
                if any(not name.endswith(".npy") or "/" in name or "\\" in name for name in names):
                    raise ValueError("invalid NPZ member name")
                fields = {name[:-4] for name in names}
                missing, extra = set(required) - fields, fields - allowed
                if missing or extra:
                    raise ValueError(f"NPZ missing fields {sorted(missing)}, unknown fields {sorted(extra)}")
                for info in infos:
                    _preflight_member(archive, info)
            handle.seek(0)
            with np.load(handle, allow_pickle=False) as source:
                return {name: source[name] for name in fields}
        except (zipfile.BadZipFile, EOFError, OSError) as exc:
            raise ValueError(f"invalid NPZ archive: {path}") from exc


def _float_array(array, name, shape=None):
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real numeric array")
    if shape is not None and tuple(array.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.asarray(array, dtype=np.float32)
    if np.isinf(out).any():
        raise ValueError(f"{name} contains infinity or overflows float32")
    return np.ascontiguousarray(out)


def _mask(array, name, shapes):
    if array.dtype.kind not in "biu" or not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must contain bool or integer 0/1 values")
    if tuple(array.shape) not in shapes:
        raise ValueError(f"{name} has invalid shape")
    return np.ascontiguousarray(array, dtype=np.bool_)


def _long_array(array, name, shape):
    if array.dtype.kind not in "iu" or tuple(array.shape) != tuple(shape):
        raise ValueError(f"{name} must be an integer array of shape {shape}")
    if array.dtype.kind == "u" and np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f"{name} contains integer outside int64 range")
    return np.ascontiguousarray(array, dtype=np.int64)


def _names(array, name, count):
    if array.dtype.kind != "U" or tuple(array.shape) != (count,):
        raise ValueError(f"{name} must be a Unicode array of shape ({count},)")
    result = [_text(str(v), name) for v in array]
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must be unique")
    return result


def _measured(values, mask, name):
    expanded = np.broadcast_to(mask, values.shape)
    if not np.isfinite(values[expanded]).all():
        raise ValueError(f"{name} measured entries must be finite")


def _observation(source, registry, phase, config, *, unit=None, cell_type_names=None):
    required = {"x", "feature_keys", "feature_mask"}
    optional = {"pos", "group_ids", "unit_ids"}
    if phase == "baseline":
        optional |= {"pi_prior", "pi_valid", "u"}
    else:
        optional |= {"cell_type_ids", "cell_type_valid"}
    arr = _npz(source, required, optional)
    x = _float_array(arr["x"], "x")
    if x.ndim != 2:
        raise ValueError("x must have shape [N,F]")
    n, f = x.shape
    if n > MAX_OBS or f > MAX_FEATURES or n * f > MAX_VALUES:
        raise ValueError("x exceeds observation/feature/element limit")
    keys = _names(arr["feature_keys"], "feature_keys", f)
    ids = torch.tensor(registry.encode(keys), dtype=torch.long)
    mask = _mask(arr["feature_mask"], "feature_mask", {(f,), (n, f)})
    expanded = np.broadcast_to(mask, x.shape)
    if not expanded.any(axis=1).all():
        raise ValueError("each observation must have at least one measured feature")
    _measured(x, mask, "x")
    result = {"x": torch.from_numpy(x), "feature_ids": ids,
              "feature_mask": torch.from_numpy(mask), "feature_keys": keys,
              "pos": None, "group_ids": None, "unit_ids": None}
    if "unit_ids" in arr:
        result["unit_ids"] = _names(arr["unit_ids"], "unit_ids", n)
    if "pos" in arr:
        pos = _float_array(arr["pos"], "pos", (n, 2))
        if not np.isfinite(pos).all():
            raise ValueError("pos must be finite")
        result["pos"] = torch.from_numpy(pos)
    if "group_ids" in arr:
        result["group_ids"] = torch.from_numpy(_long_array(arr["group_ids"], "group_ids", (n,)))
    if phase == "post":
        if "cell_type_valid" in arr and "cell_type_ids" not in arr:
            raise ValueError("cell_type_valid supplied without cell_type_ids")
        if "cell_type_ids" in arr:
            if unit != "cell":
                raise ValueError("post cell_type_ids require unit='cell', not spot")
            if cell_type_names is None:
                raise ValueError("post cell_type_ids require the declared training cell_type_names vocabulary")
            ids = _long_array(arr["cell_type_ids"], "cell_type_ids", (n,))
            valid = (_mask(arr["cell_type_valid"], "cell_type_valid", {(n,)}) if "cell_type_valid" in arr
                     else np.ones(n, dtype=np.bool_))
            if np.any(ids[valid] < 0) or np.any(ids[valid] >= len(cell_type_names)):
                raise ValueError("valid cell_type_ids outside declared vocabulary")
            result.update({"cell_type_ids": torch.from_numpy(ids), "cell_type_valid": torch.from_numpy(valid),
                           "cell_type_names": list(cell_type_names)})
    if phase == "baseline":
        result.update({"pi_prior": None, "pi_valid": None, "u": None})
        if "pi_valid" in arr and "pi_prior" not in arr:
            raise ValueError("pi_valid supplied without pi_prior")
        if "pi_prior" in arr:
            pi = _float_array(arr["pi_prior"], "pi_prior", (n, config.n_cell_types))
            valid = (_mask(arr["pi_valid"], "pi_valid", {(n,)}) if "pi_valid" in arr
                     else np.ones(n, dtype=np.bool_))
            if not np.isfinite(pi[valid]).all() or np.any(pi[valid] < 0) or not np.allclose(
                    pi[valid].sum(axis=1), 1.0, atol=1e-4, rtol=1e-4):
                raise ValueError("valid pi_prior rows must be finite, nonnegative and sum to one")
            result["pi_prior"] = torch.from_numpy(pi)
            if "pi_valid" in arr:
                result["pi_valid"] = torch.from_numpy(valid)
        if "u" in arr:
            u = _float_array(arr["u"], "u", (n, config.u_dim))
            if not np.isfinite(u).all():
                raise ValueError("u must be finite")
            result["u"] = torch.from_numpy(u)
    return result


def _read_ecm(declaration, parent, block):
    _object(declaration, "ecm", {"path", "registration_declared", "provenance", "input_phase", "patient_id",
                                "anchor_sample_id", "source_sample_id", "channel_names"},
            {"path", "registration_declared", "input_phase", "patient_id", "anchor_sample_id",
             "source_sample_id", "channel_names"})
    declared = declaration["registration_declared"]
    if type(declared) is not bool:
        raise ValueError("ecm.registration_declared must be bool")
    provenance = _provenance(declaration.get("provenance", {}), "ecm.provenance")
    path = _path(declaration["path"], parent, "ecm.path")
    arr = _npz(path, {"values", "mask", "positions", "group_ids", "anchor_indices", "channel_names"})
    values = _float_array(arr["values"], "ecm.values")
    if values.ndim != 2:
        raise ValueError("ecm.values must have shape [M,C]")
    m, c = values.shape
    if m > MAX_OBS or c > MAX_CHANNELS or m * c > MAX_VALUES:
        raise ValueError("ECM exceeds observation/channel/element limit")
    mask = _mask(arr["mask"], "ecm.mask", {(c,), (m, c)})
    _measured(values, mask, "ecm.values")
    pos = _float_array(arr["positions"], "ecm.positions", (m, 2))
    if not np.isfinite(pos).all():
        raise ValueError("ecm.positions must be finite")
    groups = _long_array(arr["group_ids"], "ecm.group_ids", (m,))
    anchors = _long_array(arr["anchor_indices"], "ecm.anchor_indices", (m,))
    names = _names(arr["channel_names"], "ecm.channel_names", c)
    if names != declaration["channel_names"]:
        raise ValueError("ECM NPZ channel_names must match the declared training vocabulary order")
    if not declared:
        if np.any(anchors != -1):
            raise ValueError("unregistered ECM must use -1 for every anchor index")
    else:
        if block.pos is None:
            raise ValueError("registered ECM requires baseline positions")
        if np.any(anchors < 0) or np.any(anchors >= block.n_obs):
            raise ValueError("registered ECM anchor index outside baseline observations")
        baseline_groups = block.effective_group_ids.numpy()
        if np.any(baseline_groups[anchors] != groups):
            raise ValueError("ECM anchors must belong to the same baseline group")
    return {"values": torch.from_numpy(values), "mask": torch.from_numpy(mask),
            "positions": torch.from_numpy(pos), "group_ids": torch.from_numpy(groups),
            "anchor_indices": torch.from_numpy(anchors), "channel_names": names,
            "registration_declared": declared, "provenance": provenance, "path": str(path),
            "input_phase": declaration["input_phase"], "patient_id": declaration["patient_id"],
            "anchor_sample_id": declaration["anchor_sample_id"], "source_sample_id": declaration["source_sample_id"]}


def _read_post_ecm(declaration, parent):
    """Load post-treatment ECM as supervision, never as model input."""
    path = _path(declaration["path"], parent, "post_ecm.path")
    arr = _npz(path, {"values", "mask", "channel_names"}, {"group_ids"})
    values = _float_array(arr["values"], "post_ecm.values")
    if values.ndim != 2:
        raise ValueError("post_ecm.values must have shape [M,C]")
    m, c = values.shape
    if m > MAX_OBS or c > MAX_CHANNELS or m * c > MAX_VALUES:
        raise ValueError("post ECM exceeds observation/channel/element limit")
    mask = _mask(arr["mask"], "post_ecm.mask", {(c,), (m, c)})
    _measured(values, mask, "post_ecm.values")
    names = _names(arr["channel_names"], "post_ecm.channel_names", c)
    if names != declaration["channel_names"]:
        raise ValueError("post ECM NPZ channel_names must match the declared channel order")
    groups = (None if "group_ids" not in arr else
              torch.from_numpy(_long_array(arr["group_ids"], "post_ecm.group_ids", (m,))))
    return {"values": torch.from_numpy(values), "mask": torch.from_numpy(mask),
            "channel_names": names, "group_ids": groups, "path": str(path),
            "input_phase": "post", "patient_id": declaration["patient_id"],
            "source_sample_id": declaration["source_sample_id"],
            "registration_declared": declaration["registration_declared"],
            "physical_group_correspondence_declared": declaration.get("physical_group_correspondence_declared", False),
            "provenance": declaration["provenance"]}


def _survival_entry(value):
    _object(value, "survival", {"endpoint", "time", "event"}, {"endpoint", "time", "event"})
    endpoint = value["endpoint"]
    if isinstance(endpoint, str):
        endpoint = _id(endpoint, "survival.endpoint")
    else:
        endpoint = _integer(endpoint, "survival.endpoint", 0)
    time = _number(value["time"], "survival.time", 0)
    event = value["event"]
    if not (type(event) is bool or (type(event) is int and event in (0, 1))):
        raise ValueError("survival.event must be bool or integer 0/1")
    return {"endpoint": endpoint, "time": time, "event": int(event)}


def _survival(value):
    if value is None:
        return None
    if not isinstance(value, list):
        return _survival_entry(value)
    if not value or len(value) > 256:
        raise ValueError("survival list must contain 1 to 256 endpoints")
    labels = [_survival_entry(item) for item in value]
    keys = [(type(item["endpoint"]).__name__, item["endpoint"]) for item in labels]
    if len(set(keys)) != len(keys):
        raise ValueError("survival endpoints must be unique")
    return labels


def _survival_signature(value):
    if value is None:
        return None
    entries = value if isinstance(value, list) else [value]
    return tuple(sorted((type(item["endpoint"]).__name__, item["endpoint"], item["time"], item["event"])
                        for item in entries))


_POST_DECLARATIONS = ("paired_unit_correspondence_declared", "same_physical_roi_declared",
                      "coordinates_registered_declared", "physical_group_correspondence_declared")


def _validate_training_authorization(record):
    # We do not accept any automatic-training flag, even true: this is not a
    # protocol for overriding a source's false flag. Its absence proves nothing.
    pending = [record]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if 'automatic_training_allowed' in value:
                raise ValueError('automatic_training_allowed source flags are not accepted for training, even when true')
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    if record.get('transition_mode', 'disabled') != 'regimen':
        return
    auth = _object(record.get('training_authorization'), 'training_authorization',
                   {'authorized', 'authorized_by', 'evidence', 'source_policy'},
                   {'authorized', 'authorized_by', 'evidence', 'source_policy'})
    if auth['authorized'] is not True:
        raise ValueError('training_authorization.authorized must explicitly be true')
    _id(auth['authorized_by'], 'training_authorization.authorized_by')
    _id(auth['evidence'], 'training_authorization.evidence')
    if auth['source_policy'] != 'independent_nonrestricted_manifest':
        raise ValueError('training authorization requires an independent nonrestricted manifest declaration')


def _validate_manifest_declarations(records, config, *, for_training=False):
    """Validate every record's declarations without opening any NPZ payload."""
    seen_samples, patients, ecm_channels = set(), {}, None
    for record in records:
        if for_training and isinstance(record, dict) and record.get('split') == 'train':
            _validate_training_authorization(record)
        _object(record, "record", {"patient_id", "sample_id", "split", "dataset_id", "baseline", "post", "condition_id",
                "transition_mode", "horizon_known", "horizon", "endpoint_id", "response", "survival",
                "provenance", "ecm", "post_ecm", "regimen", "training_authorization"}, {"patient_id", "sample_id", "split", "baseline", "endpoint_id"})
        _id(record.get("dataset_id", LEGACY_DATASET_ID), "dataset_id")
        patient = _id(record["patient_id"], "patient_id")
        sample = _id(record["sample_id"], "sample_id")
        if sample in seen_samples:
            raise ValueError("sample_id must be globally unique, including post samples")
        seen_samples.add(sample)
        split = record["split"]
        if split not in ("train", "validation", "test"):
            raise ValueError("record split must be train, validation or test")
        condition = _integer(record.get("condition_id", -1), "condition_id", -1)
        if condition >= config.n_conditions:
            raise ValueError("condition_id outside configured vocabulary")
        mode = record.get("transition_mode", "disabled")
        if mode not in ("disabled", "cohort", "drug", "regimen") or (mode == "drug" and condition == -1):
            raise ValueError("invalid transition_mode or unknown drug condition")
        regimen = normalize_regimen(record.get('regimen'), config, require_complete=mode == 'regimen')
        if regimen is not None and (condition != -1 or mode not in ('disabled', 'regimen')):
            raise ValueError('regimen cannot be mixed with legacy condition IDs or modes')
        known = record.get("horizon_known", False)
        if type(known) is not bool:
            raise ValueError("horizon_known must be bool")
        if known and "horizon" not in record:
            raise ValueError("known horizon requires an explicit horizon")
        horizon = _number(record.get("horizon", 0), "horizon", 0)
        endpoint = _integer(record["endpoint_id"], "endpoint_id", 0)
        if endpoint >= config.n_response_endpoints:
            raise ValueError("endpoint_id outside configured vocabulary")
        response = record.get("response")
        if response is not None:
            response = _number(response, "response")
            if response not in (0., 1.):
                raise ValueError("response must be binary 0/1 or null")
        survival = _survival(record.get("survival"))
        _provenance(record.get("provenance", {}), "provenance")
        signature = (split, condition, mode, regimen_declaration_key(regimen), known, horizon if known else None, endpoint, response, _survival_signature(survival))
        if patient in patients and patients[patient] != signature:
            raise ValueError("patient records disagree on split, condition, transition, horizon, endpoint or outcomes")
        patients[patient] = signature
        base = _object(record["baseline"], "baseline",
                       {"path", "input_phase", "unit", "sample_id", "assay_id", "unit_id", "modality",
                        "pi_source", "pi_kind", "provenance"}, {"path", "input_phase", "unit"})
        _text(base["path"], "baseline.path")
        if base["input_phase"] != "baseline" or base["unit"] not in ("cell", "spot"):
            raise ValueError("baseline must declare baseline input_phase and cell/spot unit")
        if "sample_id" in base and _id(base["sample_id"], "baseline.sample_id") != sample:
            raise ValueError("baseline.sample_id must equal the record sample_id")
        if _integer(base.get("assay_id", 0), "assay_id", 0) >= config.n_assays:
            raise ValueError("assay_id outside configured vocabulary")
        if _integer(base.get("unit_id", 0), "unit_id", 0) >= config.n_unit_types:
            raise ValueError("unit_id outside configured vocabulary")
        if _text(base.get("modality", "rna"), "modality") not in ("rna", "protein", "image_embedding"):
            raise ValueError("unsupported modality")
        _text(base.get("pi_source", "unavailable"), "pi_source")
        _text(base.get("pi_kind", "unavailable"), "pi_kind")
        _provenance(base.get("provenance", {}), "baseline.provenance")
        if record.get("post") is not None:
            post = _object(record["post"], "post", {"path", "input_phase", "unit", "sample_id", "provenance", *_POST_DECLARATIONS},
                           {"path", "input_phase", "unit", "sample_id"})
            _text(post["path"], "post.path")
            if post["input_phase"] != "post" or post["unit"] not in ("cell", "spot"):
                raise ValueError("post must declare post input_phase and cell/spot unit")
            post_sample = _id(post["sample_id"], "post.sample_id")
            if post_sample in seen_samples:
                raise ValueError("sample_id must be globally unique, including post samples")
            seen_samples.add(post_sample)
            _provenance(post.get("provenance", {}), "post.provenance")
            for name in _POST_DECLARATIONS:
                if name in post and type(post[name]) is not bool:
                    raise ValueError(f"post.{name} must be bool")
        if record.get("ecm") is not None:
            ecm = _object(record["ecm"], "ecm", {"path", "registration_declared", "provenance", "input_phase", "patient_id",
                          "anchor_sample_id", "source_sample_id", "channel_names"},
                          {"path", "registration_declared", "input_phase", "patient_id", "anchor_sample_id",
                           "source_sample_id", "channel_names"})
            _text(ecm["path"], "ecm.path")
            if ecm["input_phase"] != "baseline":
                raise ValueError("ECM input_phase must explicitly be baseline")
            if _id(ecm["patient_id"], "ecm.patient_id") != patient:
                raise ValueError("ECM patient_id differs from record")
            if _id(ecm["anchor_sample_id"], "ecm.anchor_sample_id") != sample:
                raise ValueError("ECM anchor_sample_id differs from baseline sample_id")
            _id(ecm["source_sample_id"], "ecm.source_sample_id")
            names = ecm["channel_names"]
            if not isinstance(names, list) or not names or len(names) > MAX_CHANNELS:
                raise ValueError("ecm.channel_names must be a nonempty bounded list")
            names = [_text(name, "ecm.channel_names") for name in names]
            if len(set(names)) != len(names):
                raise ValueError("ecm.channel_names must be unique")
            if ecm_channels is not None and names != ecm_channels:
                raise ValueError("all ECM declarations must use the same training channel order")
            ecm_channels = names
            if type(ecm["registration_declared"]) is not bool:
                raise ValueError("ecm.registration_declared must be bool")
            _provenance(ecm.get("provenance", {}), "ecm.provenance")
        if record.get("post_ecm") is not None:
            post_ecm = _object(record["post_ecm"], "post_ecm",
                               {"path", "input_phase", "patient_id", "source_sample_id", "channel_names",
                                "registration_declared", "physical_group_correspondence_declared", "provenance"},
                               {"path", "input_phase", "patient_id", "source_sample_id", "channel_names",
                                "registration_declared", "provenance"})
            _text(post_ecm["path"], "post_ecm.path")
            if post_ecm["input_phase"] != "post":
                raise ValueError("post_ecm input_phase must explicitly be post")
            if _id(post_ecm["patient_id"], "post_ecm.patient_id") != patient:
                raise ValueError("post_ecm patient_id differs from record")
            _id(post_ecm["source_sample_id"], "post_ecm.source_sample_id")
            names = post_ecm["channel_names"]
            if not isinstance(names, list) or not names or len(names) > MAX_CHANNELS:
                raise ValueError("post_ecm.channel_names must be a nonempty bounded list")
            names = [_text(name, "post_ecm.channel_names") for name in names]
            if len(set(names)) != len(names):
                raise ValueError("post_ecm.channel_names must be unique")
            for flag in ("registration_declared", "physical_group_correspondence_declared"):
                if flag in post_ecm and type(post_ecm[flag]) is not bool:
                    raise ValueError(f"post_ecm.{flag} must be bool")
            _provenance(post_ecm["provenance"], "post_ecm.provenance")


def load_virtual_manifest(path, registry, config, split=None, *, include_followup=True, for_training=False):
    """Read and validate a manifest, returning a list of :class:`VirtualRecord`.

    ``registry`` must be a frozen :class:`FeatureRegistry` whose fingerprint and
    size equal the explicit :class:`ModelConfig` binding. All manifest metadata
    is validated first; only NPZs in the requested split are read or validated.
    ``include_followup=False`` additionally skips selected-split post and
    post_ecm payloads without hiding record-level response/survival metadata.
    See the module docstring for exact schema, limits and upstream obligations.
    """
    if not isinstance(registry, FeatureRegistry) or not isinstance(config, ModelConfig):
        raise TypeError("registry and config must be FeatureRegistry and ModelConfig instances")
    config.validate()
    if config.feature_registry_sha256 != registry.sha256 or config.n_features != registry.n_features:
        raise ValueError("config registry hash or size does not match the frozen registry")
    if split is not None and split not in ("train", "validation", "test"):
        raise ValueError("split must be train, validation, test, or None")
    if type(include_followup) is not bool or type(for_training) is not bool:
        raise ValueError("include_followup and for_training must be bool")
    manifest_path = Path(path).resolve()
    with manifest_path.open("rb") as handle:
        raw = handle.read(MAX_MANIFEST_BYTES + 1)
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("manifest exceeds byte limit")
    try:
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                              parse_constant=_invalid_constant, parse_float=_finite_json_float)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("manifest must be strict UTF-8 JSON") from exc
    _object(document, "manifest", {"records", "cell_type_names", "condition_names",
                                   "response_endpoint_names"}, {"records"})
    cell_type_names = document.get("cell_type_names")
    if cell_type_names is not None:
        if not isinstance(cell_type_names, list) or len(cell_type_names) != config.n_cell_types:
            raise ValueError("cell_type_names must contain exactly config.n_cell_types entries")
        cell_type_names = [_text(name, "cell_type_names") for name in cell_type_names]
        if len(set(cell_type_names)) != len(cell_type_names):
            raise ValueError("cell_type_names must be unique")
    elif "cell_type_names" in document:
        raise ValueError("cell_type_names must be an explicit training vocabulary list")
    vocabularies = {}
    for name, dimension in (("condition_names", "n_conditions"),
                            ("response_endpoint_names", "n_response_endpoints")):
        names = document.get(name)
        if names is None:
            continue
        if not isinstance(names, list) or len(names) != getattr(config, dimension):
            raise ValueError(f"{name} must contain exactly config.{dimension} entries")
        names = [_text(value, name) for value in names]
        if len(set(names)) != len(names):
            raise ValueError(f"{name} must be unique")
        vocabularies[name] = names
    records = document["records"]
    if not isinstance(records, list) or not records or len(records) > MAX_RECORDS:
        raise ValueError("records must be a nonempty bounded array")
    _validate_manifest_declarations(records, config, for_training=for_training)
    parent = manifest_path.parent
    seen_samples, patients, result = set(), {}, []
    for record in records:
        if split is not None and record["split"] != split:
            continue
        _object(record, "record", {"patient_id", "sample_id", "split", "dataset_id", "baseline", "post", "condition_id",
                "transition_mode", "horizon_known", "horizon", "endpoint_id", "response", "survival",
                "provenance", "ecm", "post_ecm", "regimen", "training_authorization"}, {"patient_id", "sample_id", "split", "baseline", "endpoint_id"})
        dataset = _id(record.get("dataset_id", LEGACY_DATASET_ID), "dataset_id")
        patient = _id(record["patient_id"], "patient_id")
        sample = _id(record["sample_id"], "sample_id")
        row_split = record["split"]
        if row_split not in ("train", "validation", "test"):
            raise ValueError("record split must be train, validation or test")
        if sample in seen_samples:
            raise ValueError("sample_id must be globally unique, including post samples")
        seen_samples.add(sample)
        condition = _integer(record.get("condition_id", -1), "condition_id", -1)
        mode = record.get("transition_mode", "disabled")
        if mode not in ("disabled", "cohort", "drug", "regimen"):
            raise ValueError("invalid transition_mode")
        regimen = normalize_regimen(record.get('regimen'), config, require_complete=mode == 'regimen')
        if regimen is not None and (condition != -1 or mode not in ('disabled', 'regimen')):
            raise ValueError('regimen cannot be mixed with legacy condition IDs or modes')
        horizon_known = record.get("horizon_known", False)
        if type(horizon_known) is not bool:
            raise ValueError("horizon_known must be bool")
        if horizon_known and "horizon" not in record:
            raise ValueError("known horizon requires an explicit horizon")
        horizon = _number(record.get("horizon", 0), "horizon", 0)
        endpoint = _integer(record["endpoint_id"], "endpoint_id", 0)
        response = record.get("response")
        if response is not None:
            response = _number(response, "response")
            if response not in (0.0, 1.0):
                raise ValueError("response must be binary 0/1 or null")
        survival = _survival(record.get("survival"))
        provenance = _provenance(record.get("provenance", {}), "provenance")
        patient_tuple = (row_split, condition, mode, regimen_declaration_key(regimen), horizon_known, horizon if horizon_known else None, endpoint, response, _survival_signature(survival))
        if patient in patients and patients[patient] != patient_tuple:
            raise ValueError("patient records disagree on split, condition, transition, horizon, endpoint or outcomes")
        patients[patient] = patient_tuple
        base = _object(record["baseline"], "baseline",
                       {"path", "input_phase", "unit", "sample_id", "assay_id", "unit_id", "modality",
                        "pi_source", "pi_kind", "provenance"}, {"path", "input_phase", "unit"})
        if base["input_phase"] != "baseline":
            raise ValueError("baseline.input_phase must be baseline")
        if base["unit"] not in ("cell", "spot"):
            raise ValueError("baseline.unit must be cell or spot")
        if "sample_id" in base and _id(base["sample_id"], "baseline.sample_id") != sample:
            raise ValueError("baseline.sample_id must equal the record sample_id")
        baseline_path = _path(base["path"], parent, "baseline.path")
        obs = _observation(baseline_path, registry, "baseline", config)
        unit_ids = obs.pop("unit_ids")
        meta = {"feature_index_scope": "frozen_train_registry", "registry_sha256": registry.sha256,
                "registry_n_features": registry.n_features, "selected_canonical_keys": obs.pop("feature_keys"),
                "registry_reference_version": registry.reference_version, "registry_source_scope": registry.source_scope,
                "input_phase": "baseline", "spatial_unit": base["unit"], "input_path": str(baseline_path),
                "dataset_id": dataset,
                "input_provenance": _provenance(base.get("provenance", {}), "baseline.provenance")}
        if unit_ids is not None:
            meta["unit_ids"] = unit_ids
        if cell_type_names is not None:
            meta["cell_type_names"] = list(cell_type_names)
        for name, names in vocabularies.items():
            meta[name] = list(names)
        block = ObservationBlock(**obs, patient_id=patient, sample_id=sample,
                assay_id=_integer(base.get("assay_id", 0), "assay_id", 0),
                unit_id=_integer(base.get("unit_id", 0), "unit_id", 0),
                modality=_text(base.get("modality", "rna"), "modality"),
                pi_source=_text(base.get("pi_source", "unavailable"), "pi_source"),
                pi_kind=_text(base.get("pi_kind", "unavailable"), "pi_kind"),
                condition_id=condition, transition_mode=mode, horizon_known=horizon_known,
                horizon=horizon, endpoint_id=endpoint, metadata=meta, regimen=regimen).validate(config)
        followup = None
        if include_followup and record.get("post") is not None:
            post = _object(record["post"], "post", {"path", "input_phase", "unit", "sample_id", "provenance", *_POST_DECLARATIONS},
                           {"path", "input_phase", "unit", "sample_id"})
            if post["input_phase"] != "post":
                raise ValueError("post.input_phase must be post")
            if post["unit"] not in ("cell", "spot"):
                raise ValueError("post.unit must be cell or spot")
            post_sample = _id(post["sample_id"], "post.sample_id")
            if post_sample in seen_samples:
                raise ValueError("sample_id must be globally unique, including post samples")
            seen_samples.add(post_sample)
            post_path = _path(post["path"], parent, "post.path")
            followup = _observation(post_path, registry, "post", config,
                                    unit=post["unit"], cell_type_names=cell_type_names)
            followup.update({"sample_id": post_sample, "input_phase": "post", "unit": post["unit"],
                             "path": str(post_path), "provenance": _provenance(post.get("provenance", {}), "post.provenance"),
                             "registry_sha256": registry.sha256})
            followup.update({name: post.get(name, False) for name in _POST_DECLARATIONS})
            if followup["paired_unit_correspondence_declared"]:
                if unit_ids is None or followup["unit_ids"] is None or unit_ids != followup["unit_ids"]:
                    raise ValueError("paired unit correspondence requires identical explicit ordered unit_ids")
            if followup["coordinates_registered_declared"] and (block.pos is None or followup["pos"] is None):
                raise ValueError("declared coordinate registration requires positions in both phases")
            if followup["physical_group_correspondence_declared"]:
                if block.group_ids is None or followup["group_ids"] is None:
                    raise ValueError("declared group correspondence requires group IDs in both phases")
                if set(block.group_ids.tolist()) != set(followup["group_ids"].tolist()):
                    raise ValueError("declared group correspondence requires matching group label sets")
        ecm = None if record.get("ecm") is None else _read_ecm(record["ecm"], parent, block)
        ecm_followup = (None if not include_followup or record.get("post_ecm") is None else
                        _read_post_ecm(record["post_ecm"], parent))
        result.append(VirtualRecord(patient, sample, row_split, block, followup, ecm,
                                    response, survival, provenance, ecm_followup, dataset_id=dataset))
    return [record for record in result if split is None or record.split == split]
