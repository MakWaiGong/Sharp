"""FeatureRegistry contract tests; no real dataset or target-label fitting.

Only ephemeral files inside unittest-owned TemporaryDirectories are written.
"""
from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest

from bc_model.feature_registry import FeatureRegistry


TRAINING_KEYS = [
    "RNA:HGNC:CD3E", "RNA:ENSG000001.1", "RNA:ENSG000001.2",
    "PROTEIN:panelA:CD3E", "PROTEIN:panelB:CD3E",
    "PROBE:GeoMx1:CD3E", "IMAGE_EMBEDDING:encoder-v1:0",
]
REFERENCE = "explicit-feature-map-v1"


def resign(document):
    payload = {name: value for name, value in document.items() if name != "sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode("utf-8")
    document["sha256"] = hashlib.sha256(canonical).hexdigest()
    return document


class FeatureRegistryIdentityTests(unittest.TestCase):
    def setUp(self):
        self.registry = FeatureRegistry.from_training_keys(TRAINING_KEYS, REFERENCE)

    def test_training_union_is_sorted_deduplicated_and_order_independent(self):
        expected = tuple(sorted(TRAINING_KEYS))
        for seed in range(12):
            values = TRAINING_KEYS + TRAINING_KEYS[:3]
            random.Random(seed).shuffle(values)
            registry = FeatureRegistry.from_training_keys(values, REFERENCE)
            self.assertEqual(registry.keys, expected)
            self.assertEqual(registry.n_features, len(expected))
            self.assertEqual(registry.sha256, self.registry.sha256)
            self.assertEqual(registry.encode(expected), list(range(len(expected))))

    def test_datasets_reusing_registry_share_same_feature_integer(self):
        dataset_a = ["RNA:HGNC:CD3E", "RNA:ENSG000001.1", "PROTEIN:panelA:CD3E"]
        dataset_b = ["PROTEIN:panelB:CD3E", "RNA:HGNC:CD3E", "RNA:ENSG000001.2"]
        a = self.registry.encode(dataset_a)
        b = self.registry.encode(dataset_b)
        self.assertEqual(a[0], b[1])
        self.assertNotEqual(a[2], b[0])
        self.assertTrue(all(type(index) is int for index in a + b))

    def test_encode_preserves_input_column_order(self):
        original = self.registry.encode(TRAINING_KEYS)
        permutation = [4, 2, 0, 6, 1, 5, 3]
        permuted = self.registry.encode(TRAINING_KEYS[index] for index in permutation)
        self.assertEqual(permuted, [original[index] for index in permutation])

    def test_namespaces_and_panel_names_never_merge(self):
        keys = ["RNA:HGNC:CD3E", "PROTEIN:HGNC:CD3E", "PROBE:HGNC:CD3E",
                "IMAGE_EMBEDDING:HGNC:CD3E", "PROTEIN:other-panel:CD3E"]
        registry = FeatureRegistry.from_training_keys(keys, REFERENCE)
        self.assertEqual(len(set(registry.encode(keys))), len(keys))

    def test_version_and_case_are_preserved_not_aliased(self):
        keys = ["RNA:ENSG000001", "RNA:ENSG000001.1", "RNA:ENSG000001.2",
                "RNA:TP53", "RNA:Tp53", "RNA:tp53"]
        registry = FeatureRegistry.from_training_keys(keys, REFERENCE)
        self.assertEqual(set(registry.keys), set(keys))
        self.assertEqual(len(set(registry.encode(keys))), len(keys))
        # Syntax validation does NOT claim these opaque symbols have been
        # biologically canonicalized; the caller must supply a feature map.

    def test_unicode_spelling_is_exact_without_normalization(self):
        composed = "PROTEIN:panel:caf\u00e9"
        decomposed = "PROTEIN:panel:cafe\u0301"
        registry = FeatureRegistry.from_training_keys([composed, decomposed], REFERENCE)
        self.assertNotEqual(*registry.encode([composed, decomposed]))

    def test_unknown_does_not_become_zero_or_extend_registry(self):
        before = (self.registry.keys, self.registry.sha256, self.registry.n_features)
        self.assertEqual(self.registry.encode([self.registry.keys[0]]), [0])
        with self.assertRaisesRegex(ValueError, "unknown canonical"):
            self.registry.encode(["RNA:UNSEEN"])
        self.assertEqual((self.registry.keys, self.registry.sha256, self.registry.n_features), before)

    def test_duplicate_observation_columns_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate observed"):
            self.registry.encode([TRAINING_KEYS[0], TRAINING_KEYS[0]])
        self.assertEqual(FeatureRegistry.from_training_keys([TRAINING_KEYS[0]] * 3, REFERENCE).n_features, 1)

    def test_empty_training_or_observation_panel_is_rejected(self):
        with self.assertRaises(ValueError):
            FeatureRegistry.from_training_keys([], REFERENCE)
        with self.assertRaises(ValueError):
            self.registry.encode(iter(()))

    def test_namespace_and_segment_syntax_is_strict(self):
        invalid = ["", "ENSG000001", ":ENSG000001", "rna:ENSG000001", "RAN:ENSG000001",
                   "RNA", "RNA:", "RNA::ENSG000001", "RNA:ENSG000001:",
                   "PROTEIN:CD3E", "PROTEIN::CD3E", "PROBE:probe1",
                   "IMAGE_EMBEDDING:encoder-v1", "PROBE:panel:",
                   " RNA:ENSG000001", "RNA: ENSG000001", "RNA:ENSG000001 ",
                   "RNA:ENSG000001\n", "RNA:A\tB", "RNA:A\x00B", "RNA:A\u200bB"]
        for key in invalid:
            with self.subTest(key=repr(key)), self.assertRaises(ValueError):
                FeatureRegistry.from_training_keys([key], REFERENCE)
        for key in ["RNA:HGNC:1", "PROTEIN:p:m:isoform", "PROBE:p:probe:channel",
                    "IMAGE_EMBEDDING:encoder-version:dimension:layer"]:
            self.assertEqual(FeatureRegistry.from_training_keys([key], REFERENCE).encode([key]), [0])

    def test_nonstring_keys_and_implicit_mapping_iteration_are_rejected(self):
        for values in [None, "RNA:ID", b"RNA:ID", {"raw-symbol": "RNA:ID"},
                       [None], [1], [True], [b"RNA:ID"]]:
            with self.subTest(values=repr(values)), self.assertRaises(TypeError):
                FeatureRegistry.from_training_keys(values, REFERENCE)

    def test_training_scope_is_explicit_and_restricted(self):
        for scope in ["test", "train_and_test", "Train_only", "train_only ", "", None]:
            with self.subTest(scope=scope), self.assertRaises(ValueError):
                FeatureRegistry.from_training_keys(TRAINING_KEYS, REFERENCE, source_scope=scope)
        self.assertEqual(self.registry.source_scope, "train_only")

    def test_reference_version_is_required_and_not_normalized(self):
        for version in [None, 7, "", " ", "v1 ", " v1", "v\n1"]:
            with self.subTest(version=version), self.assertRaises((ValueError, TypeError)):
                FeatureRegistry.from_training_keys(TRAINING_KEYS, version)
        changed = FeatureRegistry.from_training_keys(TRAINING_KEYS, REFERENCE.upper())
        self.assertNotEqual(changed.sha256, self.registry.sha256)
        self.assertEqual(changed.reference_version, REFERENCE.upper())

    def test_registry_and_lookup_are_immutable_and_inputs_are_detached(self):
        input_keys = list(TRAINING_KEYS)
        registry = FeatureRegistry.from_training_keys(input_keys, REFERENCE)
        input_keys[0] = "RNA:some-other-key"
        self.assertEqual(registry.keys, self.registry.keys)
        for attribute, value in [("keys", ()), ("reference_version", "new"),
                                 ("source_scope", "test"), ("_sha256", "bad")]:
            with self.subTest(attribute=attribute), self.assertRaises(FrozenInstanceError):
                setattr(registry, attribute, value)
        with self.assertRaises(TypeError):
            registry._lookup[TRAINING_KEYS[0]] = 999

    def test_direct_construction_cannot_bypass_sorted_unique_contract(self):
        for keys in [list(TRAINING_KEYS), tuple(reversed(sorted(TRAINING_KEYS))),
                     ("RNA:A", "RNA:A"), ()]:
            with self.subTest(keys=keys), self.assertRaises((ValueError, TypeError)):
                FeatureRegistry(keys, REFERENCE)

    def test_registry_size_is_embedding_vocabulary_not_panel_size(self):
        import torch
        from bc_model.encoders import FeatureEncoder
        from bc_model.schemas import ModelConfig, ObservationBlock
        torch.set_num_threads(2)
        torch.manual_seed(10)
        chosen = ["RNA:HGNC:CD3E", "RNA:ENSG000001.1"]
        ids = torch.tensor(self.registry.encode(chosen), dtype=torch.long)
        config = ModelConfig(n_features=self.registry.n_features, d_model=12, feature_chunk_size=1)
        block = ObservationBlock(torch.randn(4, 2), ids, torch.ones(2, dtype=torch.bool))
        block.validate(config)
        encoder = FeatureEncoder(config).eval()
        permutation = torch.tensor([1, 0])
        reordered = ObservationBlock(block.x[:, permutation], ids[permutation], block.feature_mask)
        torch.testing.assert_close(encoder(block), encoder(reordered), atol=0, rtol=0)
        embedding = torch.nn.Embedding(self.registry.n_features, 3)
        a = torch.tensor(self.registry.encode(chosen))
        b = torch.tensor(self.registry.encode(list(reversed(chosen))))
        torch.testing.assert_close(embedding(a)[0], embedding(b)[1], atol=0, rtol=0)


class FeatureRegistryPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="bc-registry-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.path = self.root / "registry.json"
        self.registry = FeatureRegistry.from_training_keys(TRAINING_KEYS, REFERENCE)

    def document(self):
        self.registry.save(self.path)
        return json.loads(self.path.read_text(encoding="utf-8"))

    def write_fixture(self, document, name="corrupt.json"):
        path = self.root / name
        path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        return path

    def test_save_load_roundtrip_and_expected_reference(self):
        self.registry.save(self.path)
        loaded = FeatureRegistry.load(self.path, expected_reference_version=REFERENCE)
        self.assertEqual(loaded, self.registry)
        self.assertEqual(loaded.sha256, self.registry.sha256)
        self.assertEqual(loaded.encode(TRAINING_KEYS), self.registry.encode(TRAINING_KEYS))
        self.assertEqual(loaded.n_features, len(TRAINING_KEYS))

    def test_save_file_bytes_are_deterministic(self):
        self.registry.save(self.path)
        second = self.root / "second.json"
        FeatureRegistry.from_training_keys(reversed(TRAINING_KEYS), REFERENCE).save(second)
        self.assertEqual(self.path.read_bytes(), second.read_bytes())

    def test_saved_digest_is_canonical_payload_sha256(self):
        document = self.document()
        expected = document["sha256"]
        self.assertEqual(resign(document)["sha256"], expected)
        self.assertEqual(document["format_version"], FeatureRegistry.FORMAT_VERSION)
        self.assertEqual(document["n_features"], len(TRAINING_KEYS))

    def test_save_never_overwrites_existing_file(self):
        self.path.write_text("existing unrelated data", encoding="utf-8")
        before = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.registry.save(self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_save_never_overwrites_existing_symlink_target(self):
        target = self.root / "existing-target.txt"
        target.write_text("unchanged", encoding="utf-8")
        try:
            self.path.symlink_to(target)
        except (NotImplementedError, OSError):
            self.skipTest("symlink creation unavailable on this platform")
        with self.assertRaises(FileExistsError):
            self.registry.save(self.path)
        self.assertEqual(target.read_text(encoding="utf-8"), "unchanged")
        self.assertTrue(self.path.is_symlink())

    def test_save_does_not_create_unrequested_parent_directories(self):
        with self.assertRaises(FileNotFoundError):
            self.registry.save(self.root / "missing" / "registry.json")
        self.assertFalse((self.root / "missing").exists())

    def test_load_missing_file_never_creates_fallback_registry(self):
        with self.assertRaises(FileNotFoundError):
            FeatureRegistry.load(self.path)

    def test_reference_version_mismatch_is_not_silently_accepted(self):
        self.registry.save(self.path)
        for expected in [REFERENCE.upper(), "other-reference-v1", "", None]:
            if expected is None:
                self.assertEqual(FeatureRegistry.load(self.path), self.registry)
            else:
                with self.subTest(expected=expected), self.assertRaises(ValueError):
                    FeatureRegistry.load(self.path, expected_reference_version=expected)

    def test_any_payload_change_without_resigning_is_rejected(self):
        document = self.document()
        edits = [("reference_version", "another-v1"), ("source_scope", "test"),
                 ("keys", list(reversed(document["keys"]))),
                 ("keys", ["RNA:DIFFERENT"] + document["keys"][1:])]
        for index, (key, value) in enumerate(edits):
            changed = dict(document, **{key: value})
            path = self.write_fixture(changed, f"changed-{index}.json")
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                FeatureRegistry.load(path)

    def test_unsupported_format_is_rejected_even_with_valid_hash(self):
        document = self.document()
        document["format_version"] = "bc-feature-registry-v999"
        path = self.write_fixture(resign(document))
        with self.assertRaisesRegex(ValueError, "format_version"):
            FeatureRegistry.load(path)

    def test_n_features_must_be_an_exact_positive_integer_matching_keys(self):
        document = self.document()
        for index, count in enumerate([True, 0, -1, 1, 7.0, "7"]):
            changed = resign(dict(document, n_features=count))
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "n_features"):
                FeatureRegistry.load(self.write_fixture(changed, f"count-{index}.json"))

    def test_resigned_unsorted_duplicate_or_illegal_keys_still_rejected(self):
        document = self.document()
        cases = [list(reversed(document["keys"])), ["RNA:A"] * 7,
                 ["ENSG000001"] + document["keys"][1:],
                 ["PROTEIN:CD3E"] + document["keys"][1:],
                 [None] + document["keys"][1:]]
        for index, keys in enumerate(cases):
            changed = resign(dict(document, keys=keys))
            path = self.write_fixture(changed, f"keys-{index}.json")
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                FeatureRegistry.load(path)

    def test_resigned_evaluation_scope_or_empty_reference_still_rejected(self):
        document = self.document()
        for index, changes in enumerate([{"source_scope": "test"}, {"reference_version": ""}]):
            path = self.write_fixture(resign(dict(document, **changes)), f"metadata-{index}.json")
            with self.assertRaises(ValueError):
                FeatureRegistry.load(path)

    def test_missing_or_extra_fields_are_rejected(self):
        document = self.document()
        absent = dict(document); del absent["sha256"]
        extra = dict(document, unknown_fallback_id=0)
        for index, changed in enumerate([absent, extra]):
            with self.assertRaises(ValueError):
                FeatureRegistry.load(self.write_fixture(changed, f"fields-{index}.json"))

    def test_digest_format_is_checked(self):
        document = self.document()
        for index, digest in enumerate([None, True, "", "x" * 64, "A" * 64, "0" * 63]):
            path = self.write_fixture(dict(document, sha256=digest), f"digest-{index}.json")
            with self.assertRaisesRegex(ValueError, "sha256"):
                FeatureRegistry.load(path)

    def test_duplicate_json_fields_and_nonfinite_constants_are_rejected(self):
        document = self.document()
        serialized = json.dumps(document)
        duplicate = serialized[:-1] + ', "source_scope": "train_only"}'
        constant = serialized.replace('"n_features": 7', '"n_features": NaN')
        for index, text in enumerate([duplicate, constant]):
            path = self.root / f"json-invalid-{index}.json"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                FeatureRegistry.load(path)

    def test_malformed_truncated_wrong_root_and_wrong_key_container_rejected(self):
        document = self.document()
        for index, text in enumerate(["{", "[]", "null", json.dumps(document) + " trailing"]):
            path = self.root / f"invalid-{index}.json"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                FeatureRegistry.load(path)
        changed = resign(dict(document, keys={"RNA:A": 0}))
        with self.assertRaises(ValueError):
            FeatureRegistry.load(self.write_fixture(changed))

    def test_unicode_roundtrip_preserves_digest_and_namespace(self):
        keys = ["PROTEIN:panel-\u03b1:marker-1", "RNA:canonical-\u03b1"]
        registry = FeatureRegistry.from_training_keys(keys, "explicit map \u03b1 v1")
        registry.save(self.path)
        loaded = FeatureRegistry.load(self.path)
        self.assertEqual(loaded.keys, registry.keys)
        self.assertEqual(loaded.sha256, registry.sha256)


if __name__ == "__main__":
    unittest.main(verbosity=2)
