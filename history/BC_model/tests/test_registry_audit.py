"""Task-14 independent registry / H5AD provenance-boundary regressions.

Only synthetic temporary H5AD/JSON fixtures are written by tests. No original
input is opened. Model binding tests replace backbone and heads constructors
with probes, so no real backbone implementation is instantiated or executed.

Important boundaries: train_only is a caller declaration, SHA256 is integrity
rather than authority, and exact canonical identity requires an upstream
curated mapping. Low-level ObservationBlock/FeatureEncoder use is not a
substitute for the registry-bound BCModel guard or a patient-level split.
"""
from dataclasses import replace
import hashlib
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch import nn

from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig, StageOutput
from bc_model.data.h5ad import load_h5ad_block
from bc_model.data.graphs import build_spatial_graph


torch.set_num_threads(2)


class RegistryAuditCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from h5ad_fixture_options import portable_fixture_strings
        portable_fixture_strings(cls)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="bc_registry_audit_")
        self.root = Path(self.temp.name).resolve()
        if self.root.parent != Path(tempfile.gettempdir()).resolve() or not self.root.name.startswith("bc_registry_audit_"):
            raise AssertionError("Unexpected temporary-fixture cleanup target")
        self.addCleanup(self.temp.cleanup)
        self.registry = FeatureRegistry.from_training_keys(
            ["RNA:G1", "RNA:G2", "RNA:G3", "PROTEIN:panel:G1", "IMAGE_EMBEDDING:encoder-v1:dim0"],
            "audit-reference-v1",
        )
        self.path = self.root / "baseline-fixture.h5ad"
        self.write_fixture(self.path)

    def write_fixture(self, path, *, canonical=("G1", "G2", "G3"), values=None,
                      patients=("P1", "P1", "P1", "P1"), samples=None,
                      obs_fields=None, layer_mask=None, var_mask=None, spatial=True,
                      source_metadata=None):
        if values is None:
            values = np.arange(4 * len(canonical), dtype=np.float32).reshape(4, -1)
        values = np.asarray(values, dtype=np.float32)
        n, f = values.shape
        self.assertEqual(f, len(canonical))
        sample_values = ["S1"] * n if samples is None else list(samples)
        obs = pd.DataFrame({"sample_id": pd.Categorical(sample_values),
                            "spot_id": [f"source-spot-{i}" for i in range(n)]},
                           index=[f"obs-{i}" for i in range(n)])
        if patients is not None:
            obs["patient_id"] = pd.Categorical(list(patients))
        for name, sequence in (obs_fields or {}).items():
            obs[name] = pd.Categorical(list(sequence))
        var = pd.DataFrame({"canonical_gene_id": pd.Categorical(list(canonical)),
                            "gene_symbol": ["not-a-canonical-map"] * f},
                           index=[f"raw-probe-{i}" for i in range(f)])
        if var_mask is not None:
            var["measured"] = np.asarray(var_mask, dtype=bool)
        data = ad.AnnData(X=sparse.csr_matrix(values), obs=obs, var=var)
        data.layers["counts"] = sparse.csr_matrix(values)
        if layer_mask is not None:
            data.layers["measured_mask"] = sparse.csr_matrix(np.asarray(layer_mask, dtype=bool))
        if spatial:
            # Cross-slide neighbors are deliberately closer than within-slide neighbors.
            pos = np.asarray([[0., 0.], [10., 0.], [0., .1], [10., .1]], dtype=np.float32)
            data.obsm["spatial"] = pos[:n]
        else:
            data.obsm["X_umap"] = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
        if source_metadata is not None:
            data.uns["input_metadata"] = dict(source_metadata)
        data.write_h5ad(path)

    def load(self, path=None, **overrides):
        options = dict(sample_id=None, max_units=99, max_genes=99, seed=17,
                       layer=None, use_pi=False, registry=self.registry)
        options.update(overrides)
        return load_h5ad_block(self.path if path is None else path, **options)

    def same_size_registry_fixture(self):
        first = FeatureRegistry.from_training_keys(["RNA:G1", "RNA:G2"], "audit-v1")
        second = FeatureRegistry.from_training_keys(["RNA:G2", "RNA:G3"], "audit-v1")
        path = self.root / "same-gene-different-registry.h5ad"
        self.write_fixture(path, canonical=("G2",))
        a, _ = self.load(path, registry=first)
        b, _ = self.load(path, registry=second)
        return first, second, a, b


class RegistrySemanticBoundaryTests(RegistryAuditCase):
    def test_equal_vocabulary_lengths_do_not_prove_equal_feature_semantics(self):
        first, second, a, b = self.same_size_registry_fixture()
        self.assertEqual(first.n_features, second.n_features)
        self.assertNotEqual(first.sha256, second.sha256)
        self.assertEqual(a.metadata["selected_canonical_keys"], ["RNA:G2"])
        self.assertEqual(b.metadata["selected_canonical_keys"], ["RNA:G2"])
        self.assertEqual(a.feature_ids.tolist(), [1])
        self.assertEqual(b.feature_ids.tolist(), [0])
        # A witnessed boundary, NOT a claim that accepting this at model level is safe.
        config = ModelConfig(n_features=2)
        self.assertIs(a.validate(config), a)
        self.assertIs(b.validate(config), b)

    def test_shared_registry_does_preserve_gene_identity_across_different_raw_axes(self):
        first, _ = self.load()
        path = self.root / "reordered-panel.h5ad"
        values = np.arange(12, dtype=np.float32).reshape(4, 3)[:, [2, 0]]
        self.write_fixture(path, canonical=("RNA:G3", "G1"), values=values)
        second, metadata = self.load(path)
        self.assertEqual(second.feature_ids.tolist(), first.feature_ids[[2, 0]].tolist())
        np.testing.assert_array_equal(second.x.numpy(), first.x[:, [2, 0]].numpy())
        self.assertEqual(metadata["registry_sha256"], self.registry.sha256)

    def test_rna_and_protein_same_body_remain_separate_integer_features(self):
        registry = FeatureRegistry.from_training_keys(["RNA:panel:marker", "PROTEIN:panel:marker"], "audit-v1")
        path = self.root / "two-modality-identity.h5ad"
        self.write_fixture(path, canonical=("panel:marker",))
        rna, _ = self.load(path, registry=registry, namespace="RNA")
        protein, _ = self.load(path, registry=registry, namespace="PROTEIN")
        self.assertNotEqual(rna.feature_ids.item(), protein.feature_ids.item())
        self.assertEqual(rna.modality, "rna")
        self.assertEqual(protein.modality, "protein")

    def test_unknown_selected_unmeasured_feature_never_becomes_known_id_zero(self):
        path = self.root / "unknown-but-unmeasured.h5ad"
        mask = np.ones((4, 3), dtype=bool)
        mask[:, 1] = False
        self.write_fixture(path, canonical=("G1", "HELDOUT_ONLY", "G3"), layer_mask=mask)
        before = (self.registry.keys, self.registry.sha256)
        with self.assertRaises(ValueError):
            self.load(path)
        self.assertEqual((self.registry.keys, self.registry.sha256), before)
        known_zero_key = self.registry.keys[0]
        self.assertEqual(self.registry.encode([known_zero_key]), [0])

    def test_train_only_is_a_declared_scope_not_a_verified_dataset_split(self):
        # The builder has no patient/split inputs: this illustrates its honest limit.
        registry = FeatureRegistry.from_training_keys(["RNA:DECLARED_BUT_ACTUALLY_HELDOUT"], "audit-v1")
        self.assertEqual(registry.source_scope, "train_only")
        self.assertEqual(registry.encode(["RNA:DECLARED_BUT_ACTUALLY_HELDOUT"]), [0])
        with self.assertRaises(ValueError):
            FeatureRegistry.from_training_keys(["RNA:G1"], "audit-v1", source_scope="test_only")

    def test_unresolved_one_to_many_mapping_objects_are_not_silently_flattened(self):
        for unresolved in ({"raw-A": ["RNA:G1", "RNA:G2"]}, [["RNA:G1", "RNA:G2"]]):
            with self.subTest(mapping=repr(unresolved)):
                with self.assertRaises((TypeError, ValueError)):
                    FeatureRegistry.from_training_keys(unresolved, "audit-v1")
        path = self.root / "unresolved-serialized-mapping.h5ad"
        self.write_fixture(path, canonical=("G1;G2",))
        with self.assertRaises(ValueError):
            self.load(path)
        # Delimited strings remain opaque syntax if upstream deliberately registers
        # them; no biological alias/reference resolver is claimed by this API.
        opaque = FeatureRegistry.from_training_keys(["RNA:G1;G2"], "declared-opaque-reference")
        self.assertEqual(opaque.encode(["RNA:G1;G2"]), [0])

    def test_masks_remain_missing_after_canonicalization_and_count_normalization(self):
        values = np.asarray([[0., np.nan, 4.], [2., 30., 6.],
                             [1., -999., 3.], [4., 200., 0.]], dtype=np.float32)
        layer_mask = np.ones((4, 3), dtype=bool)
        layer_mask[:, 1] = False
        self.write_fixture(self.path, values=values, layer_mask=layer_mask,
                           var_mask=[True, True, True])
        local, _ = self.load(registry=None, layer="counts")
        frozen, metadata = self.load(layer="counts")
        torch.testing.assert_close(local.x, frozen.x, rtol=0, atol=0)
        np.testing.assert_array_equal(frozen.feature_mask.numpy(), layer_mask)
        expected = np.log1p(np.asarray([[0., 0., 4.], [2., 0., 6.],
                                       [1., 0., 3.], [4., 0., 0.]])
                           * (10000. / np.asarray([4., 8., 4., 4.]))[:, None])
        np.testing.assert_allclose(frozen.x.numpy(), expected, rtol=1e-6, atol=1e-6)
        self.assertTrue(frozen.feature_mask[0, 0].item())
        self.assertEqual(frozen.x[0, 0].item(), 0.)
        self.assertFalse(frozen.feature_mask[0, 1].item())
        self.assertEqual(metadata["feature_index_scope"], "frozen_train_registry")

    def test_loader_reads_are_source_preserving_and_never_fit_a_new_registry(self):
        before = (hashlib.sha256(self.path.read_bytes()).hexdigest(), self.path.stat().st_mtime_ns,
                  self.registry.keys, self.registry.sha256)
        with patch.object(FeatureRegistry, "from_training_keys", side_effect=AssertionError("inference attempted registry fit")):
            self.load()
        after = (hashlib.sha256(self.path.read_bytes()).hexdigest(), self.path.stat().st_mtime_ns,
                 self.registry.keys, self.registry.sha256)
        self.assertEqual(before, after)


class PatientAndSpatialScopeAuditTests(RegistryAuditCase):
    def assert_parent_scopes_separate_or_rejected(self, obs_fields, parents):
        self.write_fixture(self.path, obs_fields=obs_fields)
        try:
            block, metadata = self.load()
        except ValueError:
            # Failing closed on ambiguous physical grouping is acceptable.
            return
        parents = np.asarray(parents)
        for i in range(len(parents)):
            for j in range(i + 1, len(parents)):
                if parents[i] != parents[j]:
                    self.assertNotEqual(block.group_ids[i].item(), block.group_ids[j].item(),
                                        f"Different physical parents merged; group_fields={metadata['group_fields']}")
        edges = build_spatial_graph(block.pos, block.group_ids, k=1)
        for source, target in edges.T.tolist():
            self.assertEqual(parents[source], parents[target], "Spatial edges crossed known physical parents")

    def test_partial_missing_patient_ids_are_not_filled_and_marked_verified(self):
        for patients in (("P1", "P1", "", ""), ("P1", None, "P1", None)):
            with self.subTest(patients=patients):
                self.write_fixture(self.path, patients=patients)
                try:
                    block, metadata = self.load()
                except ValueError:
                    continue
                self.assertFalse(metadata["patient_mapping_verified"],
                                 "A known ID on only some rows was promoted to verified mapping for all rows")
                self.assertEqual(block.patient_id, "", "Unknown rows inherited another row's patient identity")

    def test_placeholder_patient_strings_do_not_claim_verified_identity(self):
        for placeholder in ("unknown", "UNKNOWN", "none", "NaN", "   "):
            with self.subTest(placeholder=repr(placeholder)):
                self.write_fixture(self.path, patients=[placeholder] * 4)
                try:
                    block, metadata = self.load()
                except ValueError:
                    continue
                self.assertFalse(metadata["patient_mapping_verified"])
                self.assertEqual(block.patient_id, "")

    def test_multiple_known_patients_are_rejected_before_row_subsampling(self):
        self.write_fixture(self.path, patients=["P1", "P2", "P1", "P2"])
        with self.assertRaises(ValueError):
            self.load(max_units=1)

    def test_explicit_spatial_group_cannot_hide_different_slide_scopes(self):
        self.assert_parent_scopes_separate_or_rejected(
            {"spatial_group_id": ["local-1"] * 4,
             "slide_ID_numeric": [1, 1, 2, 2], "fov": [1, 1, 1, 1]},
            [1, 1, 2, 2],
        )

    def test_explicit_spatial_group_cannot_hide_different_run_scopes(self):
        self.assert_parent_scopes_separate_or_rejected(
            {"spatial_group_id": ["local-1"] * 4,
             "Run_Tissue_name": ["runA", "runA", "runB", "runB"], "fov": [1, 1, 1, 1]},
            ["runA", "runA", "runB", "runB"],
        )

    def test_known_slides_remain_separate_when_fov_column_is_absent(self):
        self.assert_parent_scopes_separate_or_rejected(
            {"slide_ID_numeric": [1, 1, 2, 2]}, [1, 1, 2, 2],
        )

    def test_known_runs_remain_separate_when_fov_column_is_absent(self):
        self.assert_parent_scopes_separate_or_rejected(
            {"Run_Tissue_name": ["runA", "runA", "runB", "runB"]},
            ["runA", "runA", "runB", "runB"],
        )

    def test_tuple_group_keys_do_not_collide_when_names_contain_separators(self):
        self.assert_parent_scopes_separate_or_rejected(
            {"slide_ID_numeric": ["S|A", "S|A", "S", "S"],
             "fov": ["B", "B", "A|B", "A|B"]}, [1, 1, 2, 2],
        )

    def test_umap_is_not_promoted_to_physical_coordinates(self):
        self.write_fixture(self.path, spatial=False)
        block, _ = self.load()
        self.assertIsNone(block.pos)
        self.assertEqual(build_spatial_graph(block.pos, block.group_ids).shape, torch.Size([2, 0]))

    def test_source_clinical_columns_do_not_create_targets_conditions_or_baseline_claim(self):
        self.write_fixture(self.path, obs_fields={"response": [1, 1, 1, 1],
                           "condition_id": [2, 2, 2, 2], "input_phase": ["post"] * 4},
                           source_metadata={"condition_status": "known-treated", "coordinate_unit": "um"})
        block, metadata = self.load()
        self.assertEqual(block.targets, {})
        self.assertEqual(block.target_masks, {})
        self.assertEqual(block.condition_id, -1)
        self.assertEqual(block.transition_mode, "disabled")
        self.assertEqual(metadata["input_phase"], "unknown")
        self.assertFalse(metadata["clinical_labels_loaded"])
        self.assertEqual(metadata["source_input_metadata"]["coordinate_unit"], "um")


class _ProbeBackbone(nn.Module):
    """No production hierarchy is instantiated: only guard reachability is tested."""
    def __init__(self, config):
        super().__init__()
        self.config, self.calls = config, 0

    def forward(self, block):
        self.calls += 1
        z = torch.zeros(block.n_obs, self.config.d_model)
        stage = StageOutput(z=z, pooled=z.mean(0), edge_index=torch.empty((2, 0), dtype=torch.long),
                            group_values=torch.unique(block.effective_group_ids))
        return {"baseline": stage, "conditional": None}


class _ProbeHeads(nn.Module):
    def __init__(self, config):
        super().__init__()

    def forward(self, base, conditional, block):
        return {"response_logit": torch.tensor(0.)}

    def response_from_pooled(self, base, conditional, block):
        return torch.tensor(0.)


class ModelRegistryBindingGuardTests(RegistryAuditCase):
    def make_model(self, config=None, registry=None):
        module = importlib.import_module("bc_model.model")
        if config is None:
            config = ModelConfig(n_features=self.registry.n_features,
                                 feature_registry_sha256=self.registry.sha256)
            registry = self.registry
        with patch.object(module, "HierarchicalBackbone", _ProbeBackbone), \
                patch.object(module, "TaskHeads", _ProbeHeads):
            model = module.BCModel(config, registry=registry)
        self.assertIsInstance(model.backbone, _ProbeBackbone)
        return model

    def assert_rejected_before_computation(self, model, block):
        with self.assertRaises(ValueError):
            model(block)
        self.assertEqual(model.backbone.calls, 0, "Registry validation ran after model computation")

    def test_correct_frozen_registry_reaches_only_the_probe_not_real_backbone(self):
        block, _ = self.load()
        model = self.make_model()
        model(block)
        self.assertEqual(model.backbone.calls, 1)

    def test_equal_length_foreign_registry_is_rejected_before_computation(self):
        first, second, _, foreign = self.same_size_registry_fixture()
        model = self.make_model(ModelConfig(n_features=2, feature_registry_sha256=first.sha256), first)
        self.assertNotEqual(first.sha256, second.sha256)
        self.assert_rejected_before_computation(model, foreign)

    def test_forged_matching_fingerprint_does_not_hide_wrong_key_to_integer_mapping(self):
        first, _, _, foreign = self.same_size_registry_fixture()
        model = self.make_model(ModelConfig(n_features=2, feature_registry_sha256=first.sha256), first)
        forged = replace(foreign, metadata={**foreign.metadata, "registry_sha256": first.sha256})
        self.assertEqual(forged.feature_ids.tolist(), [0])
        self.assertEqual(first.encode(forged.metadata["selected_canonical_keys"]), [1])
        self.assert_rejected_before_computation(model, forged)

    def test_unbound_model_rejects_frozen_registry_input(self):
        block, _ = self.load()
        model = self.make_model(ModelConfig(n_features=self.registry.n_features))
        self.assert_rejected_before_computation(model, block)

    def test_bound_model_rejects_local_smoke_input(self):
        local, _ = self.load(registry=None)
        self.assert_rejected_before_computation(self.make_model(), local)

    def test_bound_model_rejects_missing_fingerprint_or_scope(self):
        block, _ = self.load()
        for key in ("registry_sha256", "feature_index_scope"):
            with self.subTest(missing=key):
                metadata = dict(block.metadata)
                metadata.pop(key)
                self.assert_rejected_before_computation(self.make_model(), replace(block, metadata=metadata))

    def test_bound_model_rejects_wrong_declared_vocabulary_length(self):
        block, _ = self.load()
        metadata = {**block.metadata, "registry_n_features": self.registry.n_features + 1}
        self.assert_rejected_before_computation(self.make_model(), replace(block, metadata=metadata))

    def test_bound_model_requires_valid_selected_canonical_keys(self):
        block, _ = self.load()
        for keys in (None, ["RNA:G1"], ["RNA:G1", "RNA:G1", "RNA:G3"],
                     ["RNA:G1", "RNA:UNKNOWN", "RNA:G3"]):
            with self.subTest(keys=keys):
                metadata = {**block.metadata, "selected_canonical_keys": keys}
                self.assert_rejected_before_computation(self.make_model(), replace(block, metadata=metadata))

    def test_constructor_requires_actual_registry_and_matching_length_and_hash(self):
        first, second, _, _ = self.same_size_registry_fixture()
        cases = ((ModelConfig(n_features=2, feature_registry_sha256=first.sha256), None),
                 (ModelConfig(n_features=2, feature_registry_sha256=first.sha256), second),
                 (ModelConfig(n_features=3, feature_registry_sha256=first.sha256), first),
                 (ModelConfig(n_features=2), first))
        for config, registry in cases:
            with self.subTest(config=config.to_dict(), registry=registry):
                with self.assertRaises(ValueError):
                    self.make_model(config, registry)

    def test_invalid_registry_hash_configuration_is_rejected(self):
        for digest in ("", "a" * 63, "a" * 65, "g" * 64, "A" * 64, 123):
            with self.subTest(digest=repr(digest)):
                with self.assertRaises((TypeError, ValueError)):
                    ModelConfig(feature_registry_sha256=digest).validate()

    def test_registry_hash_survives_configuration_roundtrip(self):
        config = ModelConfig(n_features=self.registry.n_features,
                             feature_registry_sha256=self.registry.sha256)
        restored = ModelConfig(**config.to_dict()).validate()
        self.assertEqual(restored.feature_registry_sha256, config.feature_registry_sha256)
        self.assertEqual(restored.n_features, config.n_features)

    def test_multiple_local_smoke_blocks_cannot_form_a_shared_patient_vocabulary(self):
        local, _ = self.load(registry=None)
        local = replace(local, metadata={**local.metadata, "input_phase": "baseline"})
        another = replace(local, sample_id="second-sample")
        model = self.make_model(ModelConfig(n_features=self.registry.n_features))
        with self.assertRaises(ValueError):
            model.forward_patient([local, another])
        self.assertEqual(model.backbone.calls, 0)

    def test_single_local_smoke_forward_remains_explicitly_unbound(self):
        local, metadata = self.load(registry=None)
        model = self.make_model(ModelConfig(n_features=self.registry.n_features))
        model(local)
        self.assertEqual(model.backbone.calls, 1)
        self.assertEqual(metadata["feature_index_scope"], "local_smoke_only")
        self.assertIsNone(model.registry)


if __name__ == "__main__":
    unittest.main(verbosity=2)
