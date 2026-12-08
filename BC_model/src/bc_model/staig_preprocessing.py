"""Training-only, explicitly layered preprocessing for STAIG inputs.

No normalization of platform-specific raw counts is inferred or performed. The
caller must choose and prepare the same numeric layer for every split. Fit accepts
ONLY training rows; split membership and group provenance remain caller assertions.
The sample_ids argument contains unique row/unit IDs, not biological sample IDs.
Validation/test unit and group IDs must be disjoint from training. group_ids must
identify patients (or a higher-level independent biological unit) across splits.
Persisted ID hashes are pseudonymous, not anonymous; low-entropy IDs can be guessed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _names(values, what):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{what} must be a sequence of unique nonempty strings")
    try:
        values = tuple(values)
    except TypeError as exc:
        raise ValueError(f"invalid {what}") from exc
    if not values or any(not isinstance(v, str) or not v.strip() for v in values) or len(set(values)) != len(values):
        raise ValueError(f"{what} must be unique nonempty strings")
    return values


def _ids(values, length, what, unique):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"invalid {what}")
    try:
        values = tuple(values)
    except TypeError as exc:
        raise ValueError(f"invalid {what}") from exc
    if len(values) != length or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError(f"{what} must contain one nonempty string per row")
    if unique and len(set(values)) != len(values):
        raise ValueError(f"{what} must be unique")
    return values


def _hash_id(value, domain):
    return hashlib.sha256((domain + "\0" + value).encode("utf-8")).hexdigest()


def _matrix(x, rows, cols):
    try:
        a = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("x must be a finite dense numeric matrix") from exc
    if a.ndim != 2 or a.shape != (rows, cols) or not np.isfinite(a).all():
        raise ValueError("x must be a finite dense matrix aligned with rows and features")
    return a


def _canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _reject_constant(value):
    raise ValueError(f"nonfinite JSON value: {value}")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


class STAIGPreprocessor:
    """Fitted immutable-by-convention feature standardizer.

    Use fit_train on a training-only matrix with patient/slice-level group IDs.
    Transform rejects missing, extra, or reordered features and layer mismatch.
    Group IDs may repeat across rows; IDs should reflect the highest independent
    biological unit, not a row index. No transform call estimates parameters.
    Set standardize=False for identity. Population standard deviation (ddof=0)
    is used; constant columns use scale 1 (and center to zero on training).
    The caller must preserve IDs globally across splits and supply honest roles.
    """

    def __init__(self, payload):
        self._payload = self._validate_payload(payload)
        self.feature_names = tuple(self._payload["feature_names"])
        self.layer = self._payload["layer"]
        self.preprocessing_id = hashlib.sha256(_canonical(self._payload)).hexdigest()

    @classmethod
    def fit_train(cls, x, *, feature_names, sample_ids, group_ids, layer, standardize=True):
        names = _names(feature_names, "feature_names")
        if not isinstance(layer, str) or not layer.strip():
            raise ValueError("explicit nonempty layer required")
        if type(standardize) is not bool:
            raise ValueError("standardize must be bool")
        if isinstance(sample_ids, (str, bytes)):
            raise ValueError("invalid sample_ids")
        try:
            samples = tuple(sample_ids)
        except TypeError as exc:
            raise ValueError("invalid sample_ids") from exc
        if not samples:
            raise ValueError("training rows must not be empty")
        samples = _ids(samples, len(samples), "sample_ids", True)
        groups = _ids(group_ids, len(samples), "group_ids", False)
        a = _matrix(x, len(samples), len(names))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            mean = a.mean(axis=0) if standardize else np.zeros(len(names))
            scale = a.std(axis=0, ddof=0) if standardize else np.ones(len(names))
        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError("nonfinite fitted statistics")
        scale[scale == 0] = 1.0
        payload = {"version": 1, "feature_names": list(names), "layer": layer,
                   "standardize": standardize, "mean": mean.tolist(), "scale": scale.tolist(),
                   "training_sample_hashes": sorted(_hash_id(v, "sample") for v in samples),
                   "training_group_hashes": sorted({_hash_id(v, "group") for v in groups})}
        return cls(payload)

    @staticmethod
    def _validate_payload(payload):
        keys = {"version", "feature_names", "layer", "standardize", "mean", "scale", "training_sample_hashes", "training_group_hashes"}
        if not isinstance(payload, dict) or set(payload) != keys or type(payload["version"]) is not int or payload["version"] != 1:
            raise ValueError("invalid checkpoint payload/version")
        names = _names(payload["feature_names"], "feature_names")
        if not isinstance(payload["layer"], str) or not payload["layer"].strip() or type(payload["standardize"]) is not bool:
            raise ValueError("invalid layer or standardize")
        for key in ("mean", "scale"):
            values = payload[key]
            if not isinstance(values, list) or len(values) != len(names) or any(type(v) not in (int, float) or not np.isfinite(v) for v in values):
                raise ValueError(f"invalid {key}")
        if any(v <= 0 for v in payload["scale"]):
            raise ValueError("scale must be positive")
        if not payload["standardize"] and (any(v != 0 for v in payload["mean"]) or any(v != 1 for v in payload["scale"])):
            raise ValueError("identity statistics inconsistent")
        for key in ("training_sample_hashes", "training_group_hashes"):
            vals = payload[key]
            if not isinstance(vals, list) or not vals or any(not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v) for v in vals) or vals != sorted(set(vals)):
                raise ValueError(f"invalid {key}")
        if len(payload["training_group_hashes"]) > len(payload["training_sample_hashes"]):
            raise ValueError("more groups than training samples")
        # Detach from mutable caller input, preserve canonical numeric representation.
        return json.loads(_canonical(payload))

    def transform(self, x, *, feature_names, sample_ids, group_ids, layer, split):
        payload = self._validate_payload(self._payload)
        if (hashlib.sha256(_canonical(payload)).hexdigest() != self.preprocessing_id
                or tuple(payload["feature_names"]) != self.feature_names or payload["layer"] != self.layer):
            raise ValueError("preprocessor state was modified")
        if _names(feature_names, "feature_names") != self.feature_names:
            raise ValueError("features missing, extra, or reordered")
        if layer != self.layer:
            raise ValueError("layer differs from training")
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation, or test")
        if isinstance(sample_ids, (str, bytes)):
            raise ValueError("invalid sample_ids")
        try:
            samples = tuple(sample_ids)
        except TypeError as exc:
            raise ValueError("invalid sample_ids") from exc
        if not samples:
            raise ValueError("empty rows not supported")
        samples = _ids(samples, len(samples), "sample_ids", True)
        groups = _ids(group_ids, len(samples), "group_ids", False)
        sample_hashes = {_hash_id(v, "sample") for v in samples}
        group_hashes = {_hash_id(v, "group") for v in groups}
        train_samples = set(self._payload["training_sample_hashes"])
        train_groups = set(self._payload["training_group_hashes"])
        if split == "train":
            if not sample_hashes <= train_samples or not group_hashes <= train_groups:
                raise ValueError("train rows/groups not present in fitted training set")
        elif sample_hashes & train_samples or group_hashes & train_groups:
            raise ValueError("validation/test overlaps training samples or groups")
        a = _matrix(x, len(samples), len(self.feature_names))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            out = (a - np.asarray(self._payload["mean"])) / np.asarray(self._payload["scale"])
        if not np.isfinite(out).all():
            raise ValueError("nonfinite transformed values")
        return out

    def save(self, path):
        """Write canonical UTF-8 JSON with a SHA-256 content checksum; no pickle."""
        payload = self._validate_payload(self._payload)
        digest = hashlib.sha256(_canonical(payload)).hexdigest()
        if digest != self.preprocessing_id:
            raise ValueError("preprocessor state was modified")
        with Path(path).open("xb") as file:
            file.write(_canonical({"payload": payload, "sha256": digest}) + b"\n")

    @classmethod
    def load(cls, path):
        try:
            obj = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant, object_pairs_hook=_unique_pairs)
            if not isinstance(obj, dict) or set(obj) != {"payload", "sha256"} or not isinstance(obj["sha256"], str):
                raise ValueError("invalid checkpoint envelope")
            payload = cls._validate_payload(obj["payload"])
            if hashlib.sha256(_canonical(payload)).hexdigest() != obj["sha256"]:
                raise ValueError("checkpoint hash mismatch")
            return cls(payload)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, OverflowError) as exc:
            raise ValueError("invalid checkpoint") from exc
