"""Analytical scores, relational leakage and supervised-probe isolation."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from user_embedding_richness import (geometric_diagnostics, dominant_categories, probe_partition,
                                     preference_probe, structural_diagnostics, classification_metrics)


class RichnessTests(unittest.TestCase):
    def test_macro_f1_uses_fixed_class_vocabulary(self):
        result = classification_metrics(["A", "A"], np.array([[1., 0., 0.], [1., 0., 0.]]), ["A", "B", "C"])
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)

    def test_collapsed_vectors_have_zero_effective_rank(self):
        result = geometric_diagnostics(np.ones((20, 4)), np.ones(20, dtype=bool))
        self.assertEqual(result["effective_rank"], 0.)
        self.assertEqual(result["constant_dimension_fraction"], 1.)

    def test_one_dimensional_signal_has_rank_one(self):
        z = np.c_[np.arange(20), np.zeros((20, 3))]
        self.assertAlmostEqual(geometric_diagnostics(z, np.ones(20, dtype=bool))["effective_rank"], 1.)

    def test_dominant_category_deterministic_ties(self):
        frame = pd.DataFrame(dict(user_id=[7, 7, 9], poi_idx=[1, 0, 1]))
        meta = pd.DataFrame(dict(poi_idx=[0, 1], category=["Arts>Museum", "Food>Cafe"]))
        labels = dominant_categories(frame, meta, np.array([7, 9, 11]))
        self.assertEqual(labels[:2].tolist(), ["Arts", "Food"])
        self.assertTrue(pd.isna(labels[2]))

    def test_user_disjoint_probe_partitions(self):
        labels = {part: np.array(["A"] * 40) for part in ("train", "val", "test")}
        split = probe_partition(np.ones(40, dtype=bool), labels, 42)
        self.assertFalse(set(split["train"]) & set(split["val"]))
        self.assertFalse(set(split["train"]) & set(split["test"]))
        self.assertFalse(set(split["val"]) & set(split["test"]))

    def test_test_labels_and_features_do_not_influence_probe_fit_or_validation(self):
        z = np.random.default_rng(1).normal(size=(40, 4))
        label = np.where(z[:, 0] > 0, "A", "B")
        labels = {part: label.copy() for part in ("train", "val", "test")}
        split = probe_partition(np.ones(40, dtype=bool), labels, 42)
        before = preference_probe(z, labels, split, ["A", "B"])
        labels["test"][split["test"]] = "B"
        z[split["test"]] = 1000
        after = preference_probe(z, labels, split, ["A", "B"])
        self.assertEqual(before["val"], after["val"])
        self.assertEqual(before["val_prior_baseline"], after["val_prior_baseline"])

    def test_structure_recall_uses_embedding_neighbours(self):
        graph = [{1: 1.}, {0: 1.}, {3: 1.}, {2: 1.}]
        z = np.eye(4)
        result = structural_diagnostics(z, graph, np.ones(4, dtype=bool))
        self.assertEqual(result["neighbour_recall_at10"], 1.)


class RelationalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("PyTorch required")
        torch.set_num_threads(1)

    def test_mure_score_matches_hand_calculation(self):
        import torch
        from user_graph_relational import RelationalUserModel
        model = RelationalUserModel("mure", 2, 1, 2)
        with torch.no_grad():
            model.ent.weight.copy_(torch.tensor([[1., 2.], [3., 4.]]))
            model.scale.weight.copy_(torch.tensor([[2., 1.]]))
            model.translation.weight.copy_(torch.tensor([[1., -1.]]))
            model.bias.weight.copy_(torch.tensor([[.2], [.3]]))
        # Forward squared distance = 5; reverse = 25; average negative + biases = -14.5.
        result = model.score(torch.tensor([0]), torch.tensor([0]), torch.tensor([1]))
        self.assertAlmostEqual(result.item(), -14.5, places=5)

    def test_all_models_symmetric_with_candidate_broadcasting(self):
        import torch
        from user_graph_relational import RelationalUserModel
        for name in ("mure", "distmult", "rescal"):
            model = RelationalUserModel(name, 5, 2, 4)
            h, r, t = torch.tensor([[0], [1]]), torch.tensor([[0], [1]]), torch.tensor([[2, 3, 4], [2, 3, 4]])
            forward = model.score(h, r, t)
            reverse = model.score(t, r, h)
            self.assertEqual(tuple(forward.shape), (2, 3))
            torch.testing.assert_close(forward, reverse)

    def test_training_triples_preserve_relations_and_exclude_heldout_pair(self):
        from user_graph_relational import training_triples
        edges = pd.DataFrame(dict(u1=[0, 0, 1], u2=[1, 1, 2],
                                  relation=["FRIEND_OF", "CO_PRESENT", "FRIEND_OF"], weight=[1., 2., 1.]))
        triples, weights, relations = training_triples(edges, np.array([[0, 1]]), np.arange(3))
        self.assertEqual(len(triples), 4)
        self.assertEqual(set(triples[:, 1]), set(relations.values()))
        self.assertNotIn(2, triples[:, [0, 2]])
        np.testing.assert_array_equal(weights, np.ones(4))

    def test_relational_training_same_seed_is_reproducible(self):
        from user_graph_relational import train_relational
        import user_graph_bench as bench
        edges = bench.project_graph(pd.DataFrame([dict(u1=u, u2=(u + step) % 20,
                                                     relation="FRIEND_OF", weight=1.)
                                                 for u in range(20) for step in (1, 3)]))
        split = bench.split_pairs(edges)
        users = np.arange(20)
        graph, _ = bench.adjacency(edges, split["train"], users)
        queries = bench.evaluation_queries(split["val"], edges[["u1", "u2"]].to_numpy(), users, 3, np.random.default_rng(42))
        args = bench.parse(["--epochs", "1", "--dim", "8", "--pairs-per-epoch", "64"])
        for name in bench.RELATIONAL_MODELS:
            a, *_ = train_relational(name, graph, edges, split["train"], users, queries, 42, args)
            b, *_ = train_relational(name, graph, edges, split["train"], users, queries, 42, args)
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
