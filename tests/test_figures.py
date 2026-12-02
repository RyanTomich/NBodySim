"""Check the publication table and figure contracts on small saved-data fixtures."""

import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
import plot


class FigureTests(unittest.TestCase):
    def test_table_only_exhibit_creates_one_latex_fragment(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = {("pbbs_cube", 256): [{"threads": 8}]}
            with patch.object(plot, "OUTPUT", root), patch.object(plot, "evaluation_data", return_value=data):
                self.assertEqual(plot.main(["--evaluation", folder, "--only", "winners"]), 0)
            table = root / "report/evaluation-comparison.tex"
            self.assertEqual(list((root / "report").iterdir()), [table])
            self.assertFalse(list(root.glob("*.png")))
            self.assertIn(r"\label{tab:pbbs-comparison}", table.read_text())
            for rule in (r"\toprule", r"\midrule", r"\bottomrule", r"\cmidrule", r"\addlinespace"):
                self.assertIn(rule, table.read_text())

    def test_missing_evaluation_fails_without_exhibits(self):
        with TemporaryDirectory() as folder, contextlib.redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit):
                plot.main(["--evaluation", folder])
            self.assertIn("No completed evaluation slices", errors.getvalue())

    def test_reject_mislabeled_and_incomplete_slices(self):
        name = "pbbs_cube/n10000"
        with TemporaryDirectory() as folder, patch.object(plot, "inputs", return_value=[name]):
            root = Path(folder)
            case = root / "force" / name
            case.mkdir(parents=True)
            (case / "summary.csv").write_text("experiment,input,family,bodies,phase\n")
            settings = case / "settings.json"
            settings.write_text(json.dumps({"experiment": "comparison", "input": name}))
            with self.assertRaisesRegex(ValueError, "settings disagree"):
                plot.evaluation_data(root, "force")
            settings.write_text(json.dumps({"experiment": "force", "input": name}))
            with self.assertRaisesRegex(ValueError, "Missing publication match"):
                plot.evaluation_data(root, "force")


if __name__ == "__main__":
    unittest.main()
