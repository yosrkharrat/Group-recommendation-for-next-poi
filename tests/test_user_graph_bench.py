"""Leakage, metric and reproducibility checks for Euclidean user embeddings."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import user_graph_bench as bench


def fixture():
    return pd.DataFrame([dict(u1=u, u2=(u + step) % 20, relation="FRIEND_OF", weight=1.)
                         for u in range(20) for step in (1, 3)])


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.edges = bench.project_graph(fixture())
        self.users = np.arange(20)
        self.split = bench.split_pairs(self.edges)

    def test_undirected_relations_stay_in_same_partition(self):
        duplicate_relation = self.edges.iloc[:1].assign(relation="CO_PRESENT", weight=2.)
        edges = bench.project_graph(pd.concat([self.edges, duplicate_relation]))
        split = bench.split_pairs(edges)
        sets = [set(map(tuple, split[name])) for name in ("train", "val", "test")]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(sum(map(len, sets)), len(self.edges))

    def test_split_is_deterministic(self):
        again = bench.split_pairs(self.edges)
        for part in self.split:
            np.testing.assert_array_equal(self.split[part], again[part])

    def test_training_graph_excludes_heldout_pairs(self):
        graph, _ = bench.adjacency(self.edges, self.split["train"], self.users)
        for part in ("val", "test"):
            for u, v in self.split[part]:
                self.assertNotIn(v, graph[u])
                self.assertNotIn(u, graph[v])

    def test_weight_scaling_uses_only_training_partition(self):
        edges = self.edges.assign(relation="CO_PRESENT")
        changed = edges.copy()
        heldout = set(map(tuple, self.split["test"]))
        mask = [tuple(pair) in heldout for pair in changed[["u1", "u2"]].to_numpy()]
        changed.loc[mask, "weight"] = 1e6
        self.assertEqual(bench.adjacency(edges, self.split["train"], self.users),
                         bench.adjacency(changed, self.split["train"], self.users))

    def test_negatives_are_distinct_and_exclude_all_observed_edges(self):
        pairs = self.edges[["u1", "u2"]].to_numpy()
        queries = bench.evaluation_queries(self.split["val"], pairs, self.users, 5, np.random.default_rng(42))
        known = set(map(tuple, pairs))
        for u, candidates in zip(*queries):
            self.assertEqual(len(set(candidates)), 6)
            for v in candidates[1:]:
                self.assertNotEqual(u, v)
                self.assertNotIn(tuple(sorted((u, v))), known)

    def test_reverse_duplicate_is_rejected(self):
        duplicate = self.edges.iloc[:1].rename(columns={"u1": "u2", "u2": "u1"})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            bench.project_graph(pd.concat([self.edges, duplicate]))

    def test_invalid_weights_and_ids_are_rejected(self):
        for field, value in (("weight", -1), ("weight", np.nan), ("u1", -.5)):
            edges = self.edges.copy(); edges[field] = edges[field].astype(float)
            edges.loc[0, field] = value
            with self.assertRaises(ValueError):
                bench.project_graph(edges)

    def test_tied_classifier_scores(self):
        result = bench.binary_metrics([1, 0, 1, 0], [0, 0, 0, 0])
        self.assertEqual(result, dict(auc=.5, ap=.5))

    def test_perfect_classifier_scores(self):
        self.assertEqual(bench.binary_metrics([1, 0, 1, 0], [3, 1, 2, 0]), dict(auc=1., ap=1.))

    def test_zero_vectors_use_average_tie_rank(self):
        result = bench.evaluate(np.zeros((4, 2)), (np.array([0]), np.array([[1, 2, 3]])))
        self.assertEqual(result["mrr"], .5)
        self.assertEqual(result["hits1"], 0.)

    def test_p_q_one_matches_first_order_walks(self):
        graph, _ = bench.adjacency(self.edges, self.split["train"], self.users)
        a = bench.walk_pairs(graph, np.random.default_rng(42), walks=1, length=5)
        b = bench.walk_pairs(graph, np.random.default_rng(42), walks=1, length=5, p=1, q=1)
        np.testing.assert_array_equal(a, b)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("PyTorch required for training checks")
        torch.set_num_threads(1)

    def test_all_models_reproduce_same_seed(self):
        edges = bench.project_graph(fixture())
        split = bench.split_pairs(edges)
        graph, _ = bench.adjacency(edges, split["train"], np.arange(20))
        queries = bench.evaluation_queries(split["val"], edges[["u1", "u2"]].to_numpy(),
                                          np.arange(20), 3, np.random.default_rng(42))
        args = bench.parse(["--epochs", "1", "--dim", "8", "--pairs-per-epoch", "128",
                            "--walks", "1", "--walk-length", "4", "--batch-size", "64"])
        for model in bench.WALK_MODELS:
            a, _ = bench.train_model(model, graph, queries, 42, args)
            b, _ = bench.train_model(model, graph, queries, 42, args)
            np.testing.assert_array_equal(a, b)
            self.assertTrue(np.isfinite(a).all())

    def test_end_to_end_artifacts_and_output_protection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            edges = root / "edges.csv"; fixture().to_csv(edges, index=False)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(social_edges_sha256=bench.file_sha256(edges),
                                               config=dict(friendship="old only"),
                                               audit=dict(checkins_used_all_train=True, friend_of_subset_of_old=True,
                                                          new_only_pairs_in_friend_of=0, heldout_repro_outings_left=0))),
                                encoding="utf-8")
            args = ["--edges", str(edges), "--manifest", str(manifest), "--out-dir", str(root / "run"),
                    "--skip-preference-probe",
                    "--seeds", "42", "43", "--epochs", "1", "--dim", "8", "--pairs-per-epoch", "64",
                    "--walks", "1", "--walk-length", "4", "--eval-negatives", "3"]
            bench.main(args)
            run = root / "run"
            summary = pd.read_csv(run / "summary.csv")
            self.assertEqual(summary.n_seeds.tolist(), [2] * len(bench.MODELS))
            selection = json.loads((run / "selection.json").read_text())
            self.assertIsNone(selection["recommendation_winner"])
            expected = summary.set_index("model").val_ap.idxmax()
            self.assertEqual(selection["graph_diagnostic_winner"], expected)
            for model in bench.MODELS:
                vectors = np.load(run / f"{model}_s42" / "user_embeddings.npy")
                self.assertEqual(vectors.shape, (20, 8))
            with self.assertRaisesRegex(ValueError, "not empty"):
                bench.main(args)


if __name__ == "__main__":
    unittest.main()
