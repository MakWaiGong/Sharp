"""Synthetic-only tests; no datasets or hospital/test labels are read."""
import copy
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from bc_model.joint_reporting import summarize_validation, write_validation_report


def row(record="r1", source="s1", patient="p1", task="A", **updates):
    result = dict(record_id=record, source_id=source, patient_key=patient,
                  isolation_key=None, task=task, endpoint=None, modality="spatial",
                  unit="roi", split="validation", status="available", reason=None,
                  metrics={"score": 0.5}, metric_scale="normalized", n_units=5, n_features=3)
    result.update(updates)
    return result


def c_row(record, patient, y, probability, source="s1", endpoint="HCCresponse", **updates):
    return row(record, source, patient, "C", endpoint=endpoint, metrics={},
               y_true=y, probability=probability, **updates)


class AggregationTests(unittest.TestCase):
    def test_patient_equal_not_roi_equal_and_input_not_mutated(self):
        rows = [row("a", patient="p1", metrics={"score": 0.0}),
                row("b", patient="p1", metrics={"score": 0.4}),
                row("c", patient="p2", metrics={"score": 1.0})]
        before = copy.deepcopy(rows)
        report = summarize_validation(rows)
        metric = report["per_source"][0]["metrics"]["score"]
        self.assertAlmostEqual(metric["value"], 0.6)
        self.assertEqual(metric["n_patients"], 2)
        self.assertEqual(len(report["per_record"]), 3)
        self.assertEqual(rows, before)

    def test_empty_missing_and_unavailable(self):
        empty = summarize_validation([], source_ids=["no-val"])
        self.assertEqual(empty["per_source"], [])
        self.assertEqual(empty["source_coverage"][0]["reason"], "no validation rows")
        report = summarize_validation([row(metrics={"score": None}),
                                       row("r2", patient="p2", status="unavailable", metrics={"score": 1})],
                                      source_ids=["s1", "no-val"])
        metric = report["per_source"][0]["metrics"]["score"]
        self.assertIsNone(metric["value"])
        self.assertEqual(metric["n_groups"], 0)
        self.assertTrue(metric["reason"])
        self.assertEqual(report["source_coverage"][1]["status"], "unavailable")
        json.dumps(report, allow_nan=False)

    def test_definitions_are_never_mixed(self):
        original = row()
        rows = [original]
        for i, (key, value) in enumerate([("endpoint", "different"), ("modality", "rna"),
                                        ("unit", "spot"), ("metric_scale", "log1p"), ("task", "B")]):
            rows.append({**original, "record_id": str(i), key: value})
        report = summarize_validation(rows)
        self.assertEqual(len(report["per_source"]), 6)
        self.assertEqual(report["cross_source"], [])
        c = summarize_validation([c_row("r1", "p", 1, 0.8, endpoint="HCCresponse"),
                                  c_row("r2", "p", 0, 0.2, endpoint="pCR")])
        self.assertEqual(len(c["per_source"]), 2)
        self.assertTrue(all(group["metrics"]["roc_auc"]["value"] is None for group in c["per_source"]))

    def test_unknown_identity_uses_isolation_then_record(self):
        report = summarize_validation([row("a", patient=None, isolation_key="i", metrics={"v": 0}),
                                       row("b", patient=None, isolation_key="i", metrics={"v": 1}),
                                       row("c", patient=None, metrics={"v": 1})])
        metric = report["per_source"][0]["metrics"]["v"]
        self.assertAlmostEqual(metric["value"], 0.75)
        self.assertEqual(metric["n_nonpatient_groups"], 2)
        self.assertEqual(metric["n_patients"], 0)
        self.assertFalse(metric["patient_independence_established"])
        self.assertEqual(metric["identity_basis"], "nonpatient_groups")

    def test_macro_and_micro_have_different_weights(self):
        report = summarize_validation([row("a", "s1", "p1", metrics={"v": 0}),
                                       row("b", "s2", "p3", metrics={"v": 1}),
                                       row("c", "s2", "p2", metrics={"v": 1})])
        metric = report["cross_source"][0]["metrics"]["v"]
        self.assertEqual(metric["source_equal_macro"]["value"], 0.5)
        self.assertAlmostEqual(metric["group_equal_micro"]["value"], 2 / 3)
        self.assertEqual(metric["group_equal_micro"]["n_sources"], 2)
        self.assertFalse(metric["group_equal_micro"]["patient_independence_established"])
        self.assertEqual(metric["group_equal_micro"]["patient_count_scope"], "distinct_declared_global_patient_keys")

    def test_cross_source_global_patient_deduplication(self):
        report = summarize_validation([row("a", "s1", "global:p", metrics={"v": 0}),
                                       row("b", "s2", "global:p", metrics={"v": 1}),
                                       row("c", "s2", "global:q", metrics={"v": 1})])
        metric = report["cross_source"][0]["metrics"]["v"]
        self.assertEqual(metric["group_equal_micro"]["value"], 0.75)
        self.assertEqual(metric["group_equal_micro"]["n_patients"], 2)
        self.assertEqual(metric["source_equal_macro"]["n_patients"], 2)
        self.assertEqual(metric["source_equal_macro"]["n_source_patient_groups"], 3)
        rows = [c_row("a", "global:p", 1, 0.6, source="s1"),
                c_row("b", "global:p", 1, 1.0, source="s2"),
                c_row("c", "global:q", 0, 0.2, source="s2")]
        metric = summarize_validation(rows)["cross_source"][0]["metrics"]["brier"]
        self.assertAlmostEqual(metric["group_equal_micro"]["value"], 0.04)
        self.assertEqual(metric["group_equal_micro"]["n_patients"], 2)
        rows[1]["y_true"] = 0
        with self.assertRaisesRegex(ValueError, "conflicting response labels"):
            summarize_validation(rows)

    def test_bad_split_always_rejected(self):
        for split in ("train", "test", "external", None, "Validation"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                summarize_validation([row(split=split)])

    def test_finite_counts_and_probability_checks(self):
        for value in (float("nan"), float("inf"), -float("inf"), True, "0.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize_validation([row(metrics={"score": value})])
        for probability in (-0.01, 1.01, math.nan, math.inf, True):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                summarize_validation([c_row("a", "p", 1, probability)])
        for count in (-1, 1.2, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                summarize_validation([row(n_units=count)])
        with self.assertRaises(ValueError):
            summarize_validation([c_row("a", "p", 2, 0.5)])

    def test_single_class_and_missing_c_labels(self):
        report = summarize_validation([c_row("a", "p1", 1, 0.8), c_row("b", "p2", 1, 0.6)])
        metrics = report["per_source"][0]["metrics"]
        self.assertAlmostEqual(metrics["brier"]["value"], 0.1)
        for name in ("roc_auc", "average_precision"):
            self.assertIsNone(metrics[name]["value"])
            self.assertIn("both classes", metrics[name]["reason"])
        no_label = summarize_validation([c_row("a", "p1", None, 0.6)])
        self.assertIsNone(no_label["per_source"][0]["metrics"]["brier"]["value"])

    def test_c_duplicate_patient_across_modality_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate response"):
            summarize_validation([c_row("a", "p", 0, 0.1),
                                  c_row("b", "p", 0, 0.2, modality="other")])
        with self.assertRaisesRegex(ValueError, "duplicate response"):
            summarize_validation([c_row("a", None, 0, 0.1, isolation_key="i"),
                                  c_row("b", None, 1, 0.9, isolation_key="i")])

    def test_c_rank_auc_ap_ties_and_pooled_single_classes(self):
        rows = [c_row("a", "a", 0, 0.1), c_row("b", "b", 1, 0.5),
                c_row("c", "c", 0, 0.5), c_row("d", "d", 1, 0.9)]
        metrics = summarize_validation(rows)["per_source"][0]["metrics"]
        self.assertAlmostEqual(metrics["roc_auc"]["value"], 0.875)
        self.assertAlmostEqual(metrics["average_precision"]["value"], 5 / 6)
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
        except ImportError:
            pass  # Analytic tied-score expectations above still run.
        else:
            y, p = [r["y_true"] for r in rows], [r["probability"] for r in rows]
            self.assertAlmostEqual(metrics["roc_auc"]["value"], roc_auc_score(y, p))
            self.assertAlmostEqual(metrics["average_precision"]["value"], average_precision_score(y, p))
            self.assertAlmostEqual(metrics["brier"]["value"], brier_score_loss(y, p))
        pooled = summarize_validation([c_row("a", "p", 0, 0.1, source="s1"),
                                       c_row("b", "q", 1, 0.9, source="s2")])["cross_source"][0]["metrics"]["roc_auc"]
        self.assertIsNone(pooled["source_equal_macro"]["value"])
        self.assertEqual(pooled["group_equal_micro"]["value"], 1)
        self.assertEqual(pooled["group_equal_micro"]["n_sources"], 2)

    def test_extra_fields_are_not_evidence_and_source_list_is_complete(self):
        r = row(secret_labels=[1, 2], globalpatient_key="x")
        result = summarize_validation([r])
        self.assertNotIn("secret_labels", result["per_record"][0])
        self.assertNotIn("globalpatient_key", result["per_record"][0])
        with self.assertRaises(ValueError):
            summarize_validation([r], source_ids=["other"])
        with self.assertRaises(ValueError):
            summarize_validation([], source_ids=["a", "a"])


class ReportTests(unittest.TestCase):
    def test_no_overwrite_new_parent_and_strict_context(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "report"
            report = write_validation_report(output, [], source_ids=["empty"], context={"seed": 42, "fold": 1, "trainconfig_hash": "caller-value"})
            self.assertFalse(report["context_verified"])
            self.assertEqual(report["figure_counts"]["total"], 0)
            before = (output / "validation.json").read_bytes()
            with self.assertRaises(FileExistsError):
                write_validation_report(output, [])
            self.assertEqual((output / "validation.json").read_bytes(), before)
            with self.assertRaises(ValueError):
                write_validation_report(root / "missing" / "report", [])
            with self.assertRaises(ValueError):
                write_validation_report(root / "invalid", [], context={"seed": math.nan})
            self.assertFalse((root / "invalid").exists())
            link = root / "link"
            link.symlink_to(root / "nonexistent", target_is_directory=True)
            with self.assertRaises(FileExistsError):
                write_validation_report(link, [])

    def test_historical_inputs_produce_named_figures_safe_paths_and_rcparams(self):
        import matplotlib
        source = "../../escape/source"
        rows = [row("a", source, "pa", "A", unit="spot"), row("b", source, "pb", "B"),
                c_row("c", "pc", 0, 0.2, source=source), c_row("d", "pd", 1, 0.8, source=source)]
        examples = [dict(source_id=source, record_id="a", task="A", split="validation",
                         pos=[[0, 1], [2, 3]], domain=[0, 1], coordinate_unit="micrometre", unit="spot"),
                    dict(source_id=source, record_id="b", task="B", split="validation",
                         observed_mean=[1, 2, 3], predicted_mean=[1.1, 1.9, 3.1],
                         feature_names=["g1", "g2", "g3"], scale="log1p counts")]
        before = dict(matplotlib.rcParams)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "report"
            report = write_validation_report(output, rows, examples=examples)
            names = {"masked_reconstruction": 1, "expression_moments": 1, "direct_response": 1}
            self.assertEqual(report["schema_version"], "2.0")
            self.assertEqual(report["figure_counts"], {"total": 3, "by_task": names})
            self.assertEqual({row['task'] for row in report['per_record']}, set(names))
            for figure in report["figures"]:
                path = output / figure["path"]
                self.assertEqual(path.parent, output / "figures")
                self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertIn("NOT CLINICAL", figure["caption"])
            self.assertEqual(json.loads((output / "validation.json").read_text()), report)
            with (output / "metrics.csv").open() as stream:
                self.assertEqual({r['task'] for r in csv.DictReader(stream)}, set(names))
            self.assertIn("cannot be simply ranked", (output / "README.md").read_text())
            self.assertFalse((Path(temporary) / "escape").exists())
        self.assertEqual(before, dict(matplotlib.rcParams))

    def test_render_does_not_require_user_tex_or_change_rc(self):
        import matplotlib
        with matplotlib.rc_context({"text.usetex": True, "text.parse_math": True}):
            with tempfile.TemporaryDirectory() as temporary:
                report = write_validation_report(Path(temporary) / "report", [
                    c_row("c", "p", 1, 0.8, source="$unknown_macro$", endpoint="$endpoint$")])
                self.assertEqual(report["figure_counts"]["total"], 1)
                self.assertTrue(matplotlib.rcParams["text.usetex"])
                self.assertTrue(matplotlib.rcParams["text.parse_math"])

    def test_no_pos_no_labels_and_bad_example_split(self):
        rows = [row(), c_row("c", "p2", None, 0.5)]
        example = dict(source_id="s1", record_id="r1", task="A", split="validation")
        with tempfile.TemporaryDirectory() as temporary:
            report = write_validation_report(Path(temporary) / "empty", rows, examples=[example])
            self.assertEqual(report["figures"], [])
            self.assertEqual(len(report["figure_omissions"]), 2)
            with self.assertRaises(ValueError):
                write_validation_report(Path(temporary) / "bad", rows, examples=[{**example, "split": "test"}])
            self.assertFalse((Path(temporary) / "bad").exists())

    def test_figure_cap_and_endpoint_separation(self):
        rows = [c_row(str(i), "p", 1, 0.9, endpoint=f"endpoint{i}") for i in range(3)]
        with tempfile.TemporaryDirectory() as temporary:
            report = write_validation_report(Path(temporary) / "report", rows)
            self.assertEqual(len(report["figures"]), 2)
            self.assertEqual(len({figure["endpoint"] for figure in report["figures"]}), 2)
            self.assertIn("maximum two", report["figure_omissions"][0]["reason"])

    def test_example_finite_shape_and_unit_checks(self):
        base = dict(source_id="s1", record_id="r1", task="A", split="validation",
                    pos=[[0, 0]], domain=[0], coordinate_unit="pixels", unit="roi")
        for change in ({"pos": [[math.nan, 0]]}, {"pos": [[0, 0, 0]]}, {"domain": []}, {"unit": "cell"}):
            with tempfile.TemporaryDirectory() as temporary, self.assertRaises(ValueError):
                write_validation_report(Path(temporary) / "bad", [row()], examples=[{**base, **change}])


if __name__ == "__main__":
    unittest.main()
