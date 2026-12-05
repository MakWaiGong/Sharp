"""Frozen, namespaced canonical-feature vocabulary for shared embeddings.

The caller must resolve aliases, ambiguous mappings and one-to-many mappings
upstream using a documented feature map.  This module only validates key
*syntax*: accepting ``RNA:TP53`` does not establish that a raw symbol is a
canonical identifier.  It never changes case, strips versions, converts a
PROBE to RNA, or decides that two differently spelled keys mean one molecule.

Build ONCE from training keys, persist that registry, then use the same loaded
registry for every dataset and split.  ``source_scope='train_only'`` is the
caller's provenance declaration, not an automatic proof of leakage avoidance.
Rebuilding separate registries can assign different integers to the same key.
Cell-type/pi and phenotype label vocabularies are separate concerns.

Accepted namespaces are RNA (one or more opaque identifier segments), and
PROTEIN / PROBE / IMAGE_EMBEDDING (at least two segments, e.g. panel:marker,
panel:probe-ID, encoder-version:dimension).  Keys contain no whitespace, control
characters or empty segments.  Their Unicode spelling is otherwise preserved,
without normalization.  Missing measurements and measured zeros remain the
adapter's mask responsibility: there is no unknown/padding integer in this
registry, and integer zero is an ordinary known feature.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import hashlib
import hmac
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import ClassVar
import unicodedata


_MIN_BODY_SEGMENTS = {"RNA": 1, "PROTEIN": 2, "PROBE": 2, "IMAGE_EMBEDDING": 2}
_FORMAT_VERSION = "bc-feature-registry-v1"
_DOCUMENT_FIELDS = frozenset({"format_version", "reference_version", "source_scope",
                              "n_features", "keys", "sha256"})


def _validate_key(key: str) -> str:
    if not isinstance(key, str):
        raise TypeError("canonical feature keys must be strings, not inferred from other values")
    if not key:
        raise ValueError("canonical feature keys must not be empty")
    if any(char.isspace() or unicodedata.category(char).startswith("C") for char in key):
        raise ValueError("canonical feature keys must not contain whitespace or control characters")
    segments = key.split(":")
    namespace = segments[0]
    if namespace not in _MIN_BODY_SEGMENTS:
        raise ValueError("unknown or missing feature namespace: " + repr(namespace))
    if len(segments) - 1 < _MIN_BODY_SEGMENTS[namespace] or any(not item for item in segments):
        raise ValueError("empty or missing canonical identifier segments in " + repr(key))
    return key


def _collect_keys(keys: Iterable[str], *, allow_duplicates: bool) -> list[str]:
    # A mapping is often an unresolved alias map.  Iterating its keys here
    # would silently discard its mapping values, so require an explicit list.
    if isinstance(keys, (str, bytes, bytearray, Mapping)):
        raise TypeError("keys must be an iterable of canonical strings, not a string or mapping")
    try:
        iterator = iter(keys)
    except TypeError as exc:
        raise TypeError("keys must be an iterable of canonical strings") from exc
    result, seen = [], set()
    for item in iterator:
        key = _validate_key(item)
        if not allow_duplicates and key in seen:
            raise ValueError("duplicate observed canonical feature: " + repr(key))
        seen.add(key)
        result.append(key)
    if not result:
        raise ValueError("at least one canonical feature key is required")
    return result


def _validate_reference_version(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("reference_version must be an explicit nonempty string")
    if (not value or value.strip() != value
            or any(unicodedata.category(char).startswith("C") for char in value)):
        raise ValueError("reference_version must be nonempty without surrounding whitespace or controls")
    return value


def _payload_digest(payload: dict) -> str:
    # This canonical JSON convention is part of the v1 on-disk format.
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field in feature registry: " + repr(key))
        result[key] = value
    return result


def _invalid_json_constant(value):
    raise ValueError("nonfinite JSON constant in feature registry: " + str(value))


@dataclass(frozen=True)
class FeatureRegistry:
    """Immutable mapping from sorted, exact canonical keys to integers.

    Prefer :meth:`from_training_keys` for construction.  Direct construction
    also enforces an already sorted, unique, nonempty tuple.  ``encode`` never
    learns new keys, returns integer IDs in input order, and rejects duplicate
    observation columns rather than implicitly summing or averaging them.

    The SHA256 is an integrity/fingerprint check, not a signature proving the
    biological reference's authority or the claimed data-split provenance.
    """

    keys: tuple[str, ...]
    reference_version: str
    source_scope: str = "train_only"
    _lookup: Mapping[str, int] = field(init=False, repr=False, compare=False)
    _sha256: str = field(init=False, repr=False, compare=False)
    FORMAT_VERSION: ClassVar[str] = _FORMAT_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.keys, tuple):
            raise TypeError("keys must be an immutable tuple; use FeatureRegistry.from_training_keys")
        values = _collect_keys(self.keys, allow_duplicates=False)
        if tuple(sorted(values)) != self.keys:
            raise ValueError("registry keys must be in deterministic lexicographic order")
        _validate_reference_version(self.reference_version)
        if self.source_scope != "train_only" or not isinstance(self.source_scope, str):
            raise ValueError("source_scope must be exactly 'train_only'; evaluation fitting is not supported")
        object.__setattr__(self, "_lookup", MappingProxyType({key: index for index, key in enumerate(self.keys)}))
        object.__setattr__(self, "_sha256", _payload_digest(self._payload()))

    @classmethod
    def from_training_keys(cls, keys: Iterable[str], reference_version: str,
                           source_scope: str = "train_only") -> "FeatureRegistry":
        """Sort/deduplicate the declared training union without alias guessing.

        Repeated keys across training datasets are expected here.  Repeated
        columns inside one observation block are *not* accepted by ``encode``.
        Never add held-out/target keys merely to make a failing encode succeed.
        """
        values = _collect_keys(keys, allow_duplicates=True)
        return cls(tuple(sorted(set(values))), reference_version, source_scope)

    @property
    def n_features(self) -> int:
        """Embedding vocabulary length, not the current assay's panel size."""
        return len(self.keys)

    @property
    def sha256(self) -> str:
        """Stable fingerprint including keys, reference version, scope and format."""
        return self._sha256

    def encode(self, keys: Iterable[str]) -> list[int]:
        """Return frozen IDs for unique observed features; no unknown sentinel."""
        values = _collect_keys(keys, allow_duplicates=False)
        missing = [key for key in values if key not in self._lookup]
        if missing:
            preview = ", ".join(repr(key) for key in missing[:5])
            suffix = " ..." if len(missing) > 5 else ""
            raise ValueError("unknown canonical feature key(s) in frozen registry: " + preview + suffix)
        return [self._lookup[key] for key in values]

    def _payload(self) -> dict:
        return {"format_version": self.FORMAT_VERSION,
                "reference_version": self.reference_version,
                "source_scope": self.source_scope,
                "n_features": self.n_features,
                "keys": list(self.keys)}

    def save(self, path: str | Path) -> None:
        """Create a UTF-8 JSON artifact exclusively; never replace existing data.

        The parent directory must already exist.  An interrupted write may
        leave a partial new artifact, which ``load`` rejects; existing files
        (including symlink paths) are never overwritten.
        """
        payload = self._payload()
        payload["sha256"] = self.sha256
        text = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False,
                          allow_nan=False) + "\n"
        with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)

    @classmethod
    def load(cls, path: str | Path, *,
             expected_reference_version: str | None = None) -> "FeatureRegistry":
        """Validate format, semantic invariants and SHA256 before returning.

        If supplied, ``expected_reference_version`` must match exactly; no
        case/whitespace/version normalization is performed.  Without it,
        internal metadata is checked and hash-bound, but compatibility with a
        caller's model/reference is still that caller's responsibility.
        """
        with Path(path).open("r", encoding="utf-8") as handle:
            document = json.load(handle, object_pairs_hook=_unique_object,
                                 parse_constant=_invalid_json_constant)
        if not isinstance(document, dict) or set(document) != _DOCUMENT_FIELDS:
            raise ValueError("feature registry must contain exactly the v1 document fields")
        if document["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported feature registry format_version")
        stored_digest = document["sha256"]
        if not isinstance(stored_digest, str) or re.fullmatch(r"[0-9a-f]{64}", stored_digest) is None:
            raise ValueError("feature registry sha256 must be 64 lowercase hexadecimal characters")
        keys = document["keys"]
        if not isinstance(keys, list):
            raise ValueError("feature registry keys must be a JSON array")
        size = document["n_features"]
        if type(size) is not int or size < 1 or size != len(keys):
            raise ValueError("feature registry n_features must match the nonempty key list")
        payload = {name: value for name, value in document.items() if name != "sha256"}
        if not hmac.compare_digest(_payload_digest(payload), stored_digest):
            raise ValueError("feature registry sha256 mismatch: content or metadata changed")
        try:
            registry = cls(tuple(keys), document["reference_version"], document["source_scope"])
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid feature registry contents: " + str(exc)) from exc
        if registry.sha256 != stored_digest:
            raise ValueError("feature registry canonical payload mismatch")
        if expected_reference_version is not None:
            _validate_reference_version(expected_reference_version)
            if registry.reference_version != expected_reference_version:
                raise ValueError("feature registry reference_version does not match expected_reference_version")
        return registry
