"""Only skip a seed after the entire notebook, including later evaluations, completed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_seeds import seed_complete


class SeedCompletionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.folder = self.root / "seed_42"; self.folder.mkdir()
        self.result = self.folder / "stage6b_results_X_hyperbolic.json"
        self.result.write_text(json.dumps(dict(seed=42)))
        self.notebook = self.folder / "stage5_seed42.ipynb"

    def tearDown(self):
        self.temp.cleanup()

    def write_notebook(self, count=1, outputs=None):
        self.notebook.write_text(json.dumps(dict(cells=[dict(cell_type="code", source=["evaluate()"],
                                                           execution_count=count, outputs=outputs or [])])))

    def test_partial_individual_results_do_not_skip_group_evaluation(self):
        self.assertFalse(seed_complete(self.root, 42, "X", "hyperbolic"))

    def test_completed_notebook_is_skipped(self):
        self.write_notebook()
        self.assertTrue(seed_complete(self.root, 42, "X", "hyperbolic"))

    def test_unexecuted_later_cell_is_not_complete(self):
        self.write_notebook(count=None)
        self.assertFalse(seed_complete(self.root, 42, "X", "hyperbolic"))

    def test_error_output_is_not_complete(self):
        self.write_notebook(outputs=[dict(output_type="error", ename="RuntimeError")])
        self.assertFalse(seed_complete(self.root, 42, "X", "hyperbolic"))

    def test_wrong_seed_is_not_complete(self):
        self.write_notebook()
        self.result.write_text(json.dumps(dict(seed=43)))
        self.assertFalse(seed_complete(self.root, 42, "X", "hyperbolic"))


if __name__ == "__main__":
    unittest.main()
