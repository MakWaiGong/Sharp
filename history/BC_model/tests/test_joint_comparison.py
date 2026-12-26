"""Synthetic metadata tests only. No training, hospital data or payload IO."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from bc_model.joint_comparison import (
    DEFAULT_PREPROCESSING, DEFAULT_SELECTION, propose_comparison_budget,
    verify_comparison_budget, audit_run_access,
)
from bc_model.joint_split import canonical_sha256


def fixtures():
    observations, assignments, pairs, endpoints = [], {}, [], []
    for index, split in enumerate(("train", "validation", "test")):
        patient = "person-" + str(index)
        for phase in ("baseline", "post"):
            rid = str(index) + "-" + phase
            observations.append({
                "record_id": rid, "source_id": "synthetic-public", "sample_id": "sample-" + rid,
                "path": "synthetic-not-opened/" + rid + ".npz", "file_sha256": "a" * 64,
                "value_transform": "raw_counts", "phase": phase, "unit": "spot", "modality": "rna",
                "source_role": "public", "patient_key": patient, "identity_scope": "global",
                "identity_evidence": "synthetic-linkage-audit/" + patient, "isolation_key": patient,
                "has_coordinates": True, "coordinate_unit": "micrometer",
                "coordinate_evidence": "synthetic-coordinate-declaration", "unit_ids": ["u1", "u2"],
                "feature_ids": ["gene:1", "gene:2"],
            })
            assignments[rid] = split
        base, post = [str(index) + "-baseline"], [str(index) + "-post"]
        pairs.append({"distribution_id": "pair-" + str(index), "patient_key": patient,
                      "source_id": "synthetic-public", "baseline_record_ids": base,
                      "post_record_ids": post, "pair_evidence": "synthetic-pair-audit",
                      "same_organ_evidence": "synthetic-breast-pair", "aggregation": "pooled_units"})
        for endpoint in ("HCC_response", "pCR"):
            endpoints.append({"endpoint_key": endpoint + "-" + str(index), "endpoint_name": endpoint,
                              "patient_key": patient, "source_id": "synthetic-public",
                              "baseline_record_ids": base, "response": index % 2,
                              "label_evidence": "synthetic-label-audit"})
    catalog = {"version": "synthetic-catalog", "models": []}
    for model in ("BCModel", "NativeBaseline"):
        catalog["models"].append({"model_id": model, "native_tasks": ["A", "B", "C"],
            "native_outputs": {"A": ["spatial_domains"], "B": ["post_distribution"], "C": ["patient_response"]},
            "required_inputs_by_output": {"A": {"spatial_domains": ["gene_expression", "spatial_coordinates"]},
                                          "B": {"post_distribution": ["gene_expression"]},
                                          "C": {"patient_response": ["gene_expression"]}},
            "execution_review": {"status": "approved", "evaluation_modes": ["inductive"],
                                 "fit_scope": "train", "evidence": "synthetic-execution-review-only"}})
    return {"version": "bc_joint_manifest_v1", "data_root": "/synthetic/not-opened",
            "observations": observations, "distribution_groups": pairs,
            "clinical_endpoints": endpoints}, assignments, catalog


def budget(task="A", **kwargs):
    manifest, assignments, catalog = fixtures()
    args = {"task": task, "output_kind": {"A": "spatial_domains", "B": "post_distribution", "C": "patient_response"}[task],
            "model_ids": ["BCModel", "NativeBaseline"], "capability_catalog": catalog}
    if task == "C":
        args["endpoint_name"] = "pCR"
    args.update(kwargs)
    return propose_comparison_budget(manifest, assignments, **args)


def run(b, model="BCModel"):
    # Synthetic reported accesses, NEVER a genuine execution trace.
    return {"model_id": model, "ledger_kind": "actual", "budget_sha256": b["budget_sha256"],
            "evaluation_mode": b["evaluation_mode"],
            "preprocessing_policy_sha256": canonical_sha256(b["preprocessing_policy"]),
            "selection_policy_sha256": canonical_sha256(b["selection_policy"]),
            "selection_usage": {"seed": b["selection_policy"]["seed"],
                                "trial_count": b["selection_policy"]["trial_count"],
                                "selection_split": "validation", "test_tuning": False},
            **deepcopy(b["expected_access"])}


class ComparisonBudgetTests(unittest.TestCase):
    def test_c_exact_endpoint_only(self):
        b = budget("C")
        self.assertTrue(all(r["phase"] == "baseline" for r in b["records"]))
        self.assertEqual({r["endpoint_name"] for r in b["expected_access"]["label_access_ledger"]}, {"pCR"})
        self.assertEqual(len(b["expected_access"]["label_access_ledger"]), 3)
        self.assertEqual(len([g for g in b["excluded_groups"] if g["reasons"] == ["different_endpoint"]]), 3)
        self.assertNotIn("response", b["records"][0])
        with self.assertRaises(ValueError):
            budget("C", endpoint_name=None)

    def test_a_has_no_post_or_clinical_supervision(self):
        b = budget()
        self.assertEqual(b["expected_access"]["label_access_ledger"], [])
        self.assertTrue(all(r["phase"] == "baseline" for r in b["records"]))
        self.assertEqual(len(b["included_record_ids"]), 3)
        self.assertEqual(len(b["excluded_records"]), 3)
        self.assertEqual(b["groups"], [])

    def test_b_keeps_original_pairs_and_source_target_features(self):
        b = budget("B")
        self.assertEqual(len(b["groups"]), 3)
        self.assertEqual(len(b["included_record_ids"]), 6)
        self.assertEqual(b["expected_access"]["label_access_ledger"], [])
        self.assertEqual(b["expected_access"]["payload_access_ledger"][1]["role"], "fit_target")
        self.assertEqual(set(b["groups"][0]["feature_contract"]), {"0-baseline", "0-post"})

    def test_real_catalog_native_b_c_fail_closed(self):
        # This reads a source configuration, never data or model weights.
        path = Path(__file__).resolve().parents[1] / "configs" / "task_models_v1.json"
        catalog = json.loads(path.read_text(encoding="utf-8"))
        for task in ("B", "C"):
            b = budget(task, model_ids=["BCModel", "GraphST"], capability_catalog=catalog)
            self.assertEqual(b["status"], "unavailable")
            self.assertEqual(b["model_ids"], ["BCModel", "GraphST"])
            self.assertEqual(b["included_record_ids"], [])
            self.assertTrue(any("native_output_unsupported" in r for r in b["unavailable_reasons"]))
        b = budget(model_ids=["BCModel", "GraphST"], capability_catalog=catalog)
        self.assertEqual(b["status"], "pending_execution_review")
        self.assertIn("execution_mode_unreviewed:GraphST:inductive", b["pending_reviews"])

    def test_unknown_model_not_silently_removed(self):
        b = budget(model_ids=["BCModel", "not-registered"])
        self.assertEqual(b["status"], "unavailable")
        self.assertIn("not-registered", b["model_ids"])
        self.assertEqual(len(b["excluded_records"]), 6)

    def test_hospital_excluded_from_every_stage(self):
        m, a, c = fixtures()
        row = deepcopy(m["observations"][0])
        row.update(record_id="hospital", patient_key="hospital-person", isolation_key="hospital-person",
                   source_id="TNBC_Hospital_40", source_role="sealed_external", path="TNBC_Hospital_40/not-opened.npz")
        m["observations"].append(row)
        a["hospital"] = "external"
        b = propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)
        self.assertNotIn("hospital", b["included_record_ids"])
        self.assertIn("hospital_or_external_excluded", next(r for r in b["excluded_records"] if r["record_id"] == "hospital")["reasons"])
        a["hospital"] = "train"
        with self.assertRaises(ValueError):
            propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)

    def test_global_patient_cross_split_rejected(self):
        m, a, c = fixtures()
        a["0-post"] = "test"
        with self.assertRaisesRegex(ValueError, "global patient"):
            propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)

    def test_unknown_identity_source_locked_and_flagged(self):
        m, a, c = fixtures()
        for row in m["observations"]:
            row.update(patient_key=None, identity_evidence=None, identity_scope="unknown")
            a[row["record_id"]] = "train"
        b = propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)
        self.assertTrue(all("not_patient_independence" in r["identity_status"] for r in b["records"]))
        a["2-baseline"] = "test"
        with self.assertRaises(ValueError):
            propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)

    def test_source_local_identity_not_independence(self):
        m, a, c = fixtures()
        for row in m["observations"]:
            row["identity_scope"] = "source_local"
        b = propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)
        self.assertTrue(all("not_patient_independence" in r["identity_status"] for r in b["records"]))

    def test_missing_coordinates_excludes_whole_common_record(self):
        m, a, c = fixtures()
        m["observations"][0]["has_coordinates"] = False
        b = propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel", "NativeBaseline"], capability_catalog=c)
        self.assertNotIn("0-baseline", b["included_record_ids"])
        reason = next(r for r in b["excluded_records"] if r["record_id"] == "0-baseline")
        self.assertTrue(any("spatial_coordinates" in text for text in reason["reasons"]))

    def test_reference_prose_not_verified_input(self):
        m, a, c = fixtures()
        c["models"][0]["required_inputs"] = ["single-cell reference exists"]
        c["models"][0]["required_inputs_by_output"]["A"]["spatial_domains"] = ["single_cell_reference"]
        b = propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)
        self.assertEqual(b["status"], "unavailable")

    def test_full_digest_and_capability_mutation(self):
        m, a, c = fixtures()
        b = budget()
        self.assertTrue(verify_comparison_budget(b, m, a, c))
        changed = deepcopy(b)
        changed["selection_policy"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "digest"):
            verify_comparison_budget(changed)
        c["models"][0]["native_tasks"] = []
        with self.assertRaises(ValueError):
            verify_comparison_budget(b, m, a, c)
        m["clinical_endpoints"][0]["response"] = 1
        with self.assertRaises(ValueError):
            verify_comparison_budget(b, m, a, fixtures()[2])

    def test_audit_missing_and_excess_records(self):
        b = budget()
        r = run(b)
        self.assertTrue(audit_run_access(b, r)["reported_access_matches_budget"])
        r["payload_access_ledger"].pop()
        audit = audit_run_access(b, r)
        self.assertFalse(audit["reported_access_matches_budget"])
        self.assertEqual(len(audit["differences"]["payload_access_ledger"]["missing"]), 1)
        r = run(b)
        r["payload_access_ledger"].append(deepcopy(r["payload_access_ledger"][0]))
        self.assertEqual(len(audit_run_access(b, r)["differences"]["payload_access_ledger"]["excess"]), 1)

    def test_sample_unit_feature_and_stage_mismatch(self):
        b = budget()
        for field, replacement in (("unit_ids", ["u2"]), ("feature_ids", ["gene:2"]),
                                   ("sample_id", "different-sample"), ("source_id", "different-source"),
                                   ("stage", "test"), ("role", "fit_target")):
            left, right = run(b), run(b, "NativeBaseline")
            right["payload_access_ledger"][0][field] = replacement
            audit = audit_run_access(b, [left, right])
            self.assertFalse(audit["same_reported_access"], field)
            diff = audit["cross_run_differences"]["payload_access_ledger"]
            self.assertTrue(diff["missing"] and diff["excess"])

    def test_labels_wrong_endpoint_missing_excess(self):
        b = budget("C")
        left, right = run(b), run(b, "NativeBaseline")
        right["label_access_ledger"][0]["endpoint_name"] = "HCC_response"
        audit = audit_run_access(b, [left, right])
        self.assertFalse(audit["same_reported_access"])
        self.assertTrue(audit["cross_run_differences"]["label_access_ledger"]["missing"])
        self.assertTrue(audit["cross_run_differences"]["label_access_ledger"]["excess"])

    def test_shared_resource_hash_and_fit_scope(self):
        resource = {"resource_id": "synthetic-weights", "sha256": "b" * 64,
                    "role": "pretrainedweights", "input_token": None, "record_ids": [],
                    "allowed_stages": ["train"], "fit_scope": "none"}
        b = budget(extra_resources=[resource])
        self.assertEqual(len(b["extra_resources"]), 1)
        left, right = run(b), run(b, "NativeBaseline")
        right["resource_access_ledger"][0]["sha256"] = "c" * 64
        self.assertFalse(audit_run_access(b, [left, right])["same_reported_access"])
        right = run(b, "NativeBaseline")
        right["fit_resource_ids"] = ["unbudgeted-STAIG"]
        self.assertFalse(audit_run_access(b, [left, right])["same_reported_access"])
        right = run(b, "NativeBaseline")
        right["fit_record_ids"].append("2-baseline")
        self.assertFalse(audit_run_access(b, right)["reported_access_matches_budget"])
        with self.assertRaises(ValueError):
            budget(extra_resources=[{"resource_id": "unhashed"}])

    def test_missing_axes_cannot_be_actual_equality(self):
        m, a, c = fixtures()
        del m["observations"][0]["unit_ids"]
        b = propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)
        self.assertEqual(b["status"], "pending_execution_review")
        self.assertFalse(audit_run_access(b, run(b))["reported_access_matches_budget"])

    def test_subsets_exact_and_caps_rejected(self):
        selection = deepcopy(DEFAULT_SELECTION)
        selection["subsets"] = {"0-baseline": {"unit_ids": ["u2"], "feature_ids": ["gene:2"]}}
        b = budget(selection_policy=selection)
        self.assertEqual(b["expected_access"]["payload_access_ledger"][0]["unit_ids"], ["u2"])
        self.assertTrue(audit_run_access(b, run(b))["reported_access_matches_budget"])
        selection["subsets"]["0-baseline"] = {"max_units": 1, "max_features": 1}
        with self.assertRaises(ValueError):
            budget(selection_policy=selection)

    def test_modes_not_mixed_and_unreviewed_stays_pending(self):
        b = budget()
        left, right = run(b), run(b, "NativeBaseline")
        right["evaluation_mode"] = "transductive"
        self.assertFalse(audit_run_access(b, [left, right])["same_reported_access"])
        self.assertEqual(budget(evaluation_mode="transductive")["status"], "unavailable")
        m, a, c = fixtures()
        del c["models"][0]["execution_review"]
        b = propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)
        self.assertEqual(b["status"], "pending_execution_review")
        self.assertFalse(audit_run_access(b, run(b))["strict_comparison_eligible"])

    def test_declared_ledger_is_not_execution_proof(self):
        b = budget()
        r = run(b)
        r["ledger_kind"] = "declared"
        self.assertFalse(audit_run_access(b, r)["reported_access_matches_budget"])
        self.assertIn("hidden access", " ".join(b["limitations"]))

    def test_selection_usage_uses_json_types_not_python_equality(self):
        b = budget()
        r = run(b)
        r["selection_usage"]["seed"] = False
        self.assertFalse(audit_run_access(b, r)["reported_access_matches_budget"])

    def test_preprocessing_cannot_fit_validation(self):
        p = deepcopy(DEFAULT_PREPROCESSING)
        p["fit_scope"] = "train_and_validation"
        with self.assertRaises(ValueError):
            budget(preprocessing_policy=p)

    def test_overlapping_pair_exclusion_is_transitive(self):
        m, a, c = fixtures()
        extra = deepcopy(m["observations"][1])
        extra["record_id"] = "later-post"
        # Keep the original modality but remove a required coordinate declaration.
        extra["has_coordinates"] = False
        m["observations"].append(extra)
        a["later-post"] = "train"
        pair = deepcopy(m["distribution_groups"][0])
        pair["distribution_id"] = "later-pair"
        pair["post_record_ids"] = ["later-post"]
        m["distribution_groups"].append(pair)
        c["models"][0]["required_inputs_by_output"]["B"]["post_distribution"] = ["spatial_coordinates"]
        b = propose_comparison_budget(m, a, task="B", output_kind="post_distribution", model_ids=["BCModel"], capability_catalog=c)
        self.assertNotIn("0-baseline", b["included_record_ids"])
        self.assertNotIn("0-post", b["included_record_ids"])
        self.assertNotIn("later-post", b["included_record_ids"])

    def test_unknown_required_token_is_not_inferred(self):
        m, a, c = fixtures()
        c["models"][0]["required_inputs_by_output"]["A"]["spatial_domains"] = ["future_unknown_token"]
        for row in m["observations"]:
            row["declared_inputs"] = ["future_unknown_token"]
        b = propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)
        self.assertEqual(b["status"], "unavailable")

    def test_resources_are_declared_not_authenticated(self):
        resource = {"resource_id": "reference", "sha256": "b" * 64, "role": "referenceannotations",
                    "input_token": None, "record_ids": [], "allowed_stages": ["train"], "fit_scope": "none"}
        b = budget(extra_resources=[resource])
        self.assertEqual(b["status"], "pending_execution_review")
        self.assertIn("extra_resource_provenance_requires_review:reference", b["pending_reviews"])
        resource["resource_id"] = "hospital_tnbc_40"
        self.assertEqual(budget(extra_resources=[resource])["status"], "unavailable")
        resource["resource_id"], resource["role"] = "response-labels", "other_endpoint_labels"
        self.assertEqual(budget(extra_resources=[resource])["status"], "unavailable")

    def test_missing_malformed_ledgers_fail_closed(self):
        b = budget()
        left, right = run(b), run(b, "NativeBaseline")
        left["payload_access_ledger"] = None
        self.assertFalse(audit_run_access(b, [left, right])["same_reported_access"])
        left = run(b)
        del left["label_access_ledger"]
        self.assertFalse(audit_run_access(b, [left, right])["same_reported_access"])

    def test_metadata_functions_do_not_open_files(self):
        from unittest.mock import patch
        m, a, c = fixtures()
        with patch("builtins.open", side_effect=AssertionError("payload/file IO forbidden")):
            b = propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)
            verify_comparison_budget(b, m, a, c)
            self.assertTrue(audit_run_access(b, run(b))["reported_access_matches_budget"])

    def test_no_input_mutation_deterministic_json(self):
        m, a, c = fixtures()
        originals = deepcopy((m, a, c))
        b = propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c)
        self.assertEqual((m, a, c), originals)
        self.assertEqual(json.loads(json.dumps(b)), b)
        self.assertEqual(b, propose_comparison_budget(m, a, task="A", output_kind="spatial_domains", model_ids=["BCModel"], capability_catalog=c))


if __name__ == "__main__":
    unittest.main()
