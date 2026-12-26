"""These tests use repository metadata only, never clinical or upstream files."""
import unittest
from unittest.mock import patch

from tools import check_layout as layout


class LayoutTest(unittest.TestCase):
    def test_checkout(self):
        layout.check()

    def reject_change(self, change, error):
        load = layout.load

        def read(root, path):
            value = load(root, path)
            if path.startswith("experiments/"):
                change(value)
            return value

        with patch.object(layout, "load", side_effect=read), self.assertRaisesRegex(ValueError, error):
            layout.check()

    def test_reject_truth_as_input(self):
        self.reject_change(lambda doc: doc["variants"][0]["features"].append("J1"), "target in inputs")

    def test_reject_unregistered_method(self):
        self.reject_change(lambda doc: doc["variants"][0].update(method="unregistered"), "unknown method")

    def test_reject_duplicate_variant(self):
        self.reject_change(lambda doc: doc["variants"].append(doc["variants"][0]), "Duplicate variant")
