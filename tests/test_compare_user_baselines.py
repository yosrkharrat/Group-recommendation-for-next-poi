"""Legacy aggregation, split isolation and provenance gating."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import compare_user_baselines as baseline


class LegacyBaselineTests(unittest.TestCase):
    def test_smoothing_uses_only_training_pairs_and_keeps_relations_together(self):
        edges = pd.DataFrame(dict(u1=[1, 1, 4], u2=[4, 4, 7],
                                  relation=["FRIEND_OF", "CO_PRESENT", "CO_PRESENT"], weight=[1., 2., 1.]))
        train = baseline.training_edges_only(edges, np.array([[4, 1]]))
        self.assertEqual(len(train), 2)
        self.assertEqual(set(train.relation), {"FRIEND_OF", "CO_PRESENT"})
        self.assertNotIn(7, train.u2)

    def test_original_user_ids_are_mapped_without_assuming_dense_rows(self):
        train = pd.DataFrame(dict(user_id=[1, 1, 7], poi_idx=[0, 0, 1]))
        poi = np.array([[.1, 0.], [0., .2]])
        empty = pd.DataFrame(columns=["u1", "u2", "relation", "weight"])
        tangent, ball, info = baseline.legacy_vectors(train, poi, np.array([7, 1, 4]), empty)
        np.testing.assert_allclose(ball, [poi[1], poi[0], [0., 0.]], atol=1e-12)
        self.assertEqual(info["with_history_or_smoothing"], 2)
        self.assertTrue(np.isfinite(tangent).all())

    def test_no_smoothing_is_independent_of_supplied_edges(self):
        train = pd.DataFrame(dict(user_id=[0, 1], poi_idx=[0, 1]))
        poi = np.array([[.1, 0.], [0., .2]])
        edges = pd.DataFrame(dict(u1=[0], u2=[1], relation=["CO_PRESENT"], weight=[1.]))
        a, *_ = baseline.legacy_vectors(train, poi, np.arange(2), edges, "none")
        b, *_ = baseline.legacy_vectors(train, poi, np.arange(2), edges.iloc[:0], "none")
        np.testing.assert_array_equal(a, b)

    def test_copresence_changes_signature(self):
        train = pd.DataFrame(dict(user_id=[0, 1], poi_idx=[0, 1]))
        poi = np.array([[.1, 0.], [0., .2]])
        edges = pd.DataFrame(dict(u1=[0], u2=[1], relation=["CO_PRESENT"], weight=[1.]))
        old, *_ = baseline.legacy_vectors(train, poi, np.arange(2), edges, "none")
        new, _, info = baseline.legacy_vectors(train, poi, np.arange(2), edges, "copresence")
        self.assertFalse(np.array_equal(old, new))
        self.assertEqual(info["n_moved_global"], 2)

    def test_native_hyperbolic_ranking(self):
        points = np.array([[0., 0.], [.1, 0.], [.9, 0.]])
        result = baseline.native_hyperbolic_metrics(points, (np.array([0]), np.array([[1, 2]])))
        self.assertEqual(result["mrr"], 1.)
        self.assertEqual(result["auc"], 1.)

    def test_unverified_artifact_status_is_explicit(self):
        with patch.object(baseline, "validate_poi_artifacts", side_effect=ValueError("missing provenance")):
            result = baseline.artifact_status("old.npy", {}, "meta.csv")
        self.assertFalse(result["verified"])
        self.assertEqual(result["reason"], "missing provenance")

    def test_verified_provenance_is_retained(self):
        provenance = dict(seed=44, model="murp")
        with patch.object(baseline, "validate_poi_artifacts", return_value=provenance):
            result = baseline.artifact_status("new.npy", {}, "meta.csv")
        self.assertTrue(result["verified"])
        self.assertEqual(result["provenance"], provenance)

    def test_real_validator_accepts_matching_sidecar(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            embedding = root / "embedding.npy"; np.save(embedding, np.array([[.1, 0.]]))
            graph = root / "kg_manifest.json"
            graph.write_text(json.dumps(dict(outing_guard_policy={})))
            triples = root / "kg_triples.pt"; triples.write_bytes(b"fixture")
            metadata = root / "metadata.csv"; metadata.write_text("poi_idx\n0\n")
            provenance = dict(version="kge-embedding-v1", model="murp", seed=44,
                              embedding_sha256=baseline.file_sha256(embedding),
                              kg_manifest_sha256=baseline.file_sha256(graph),
                              kg_triples_sha256=baseline.file_sha256(triples),
                              metadata_sha256=baseline.file_sha256(metadata), outing_guard_policy={})
            Path(str(embedding) + ".manifest.json").write_text(json.dumps(provenance))
            self.assertTrue(baseline.artifact_status(embedding, {}, metadata)["verified"])

    def test_strict_mode_refuses_unverified_artifact_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); benchmark = root / "benchmark"; benchmark.mkdir()
            edges = root / "edges.csv"; edges.write_text("edges")
            manifest = root / "manifest.json"; manifest.write_text("{}")
            protocol = dict(config=dict(skip_preference_probe=False, edges=str(edges), manifest=str(manifest),
                                        probe_guard_sets=[], probe_data_dir=str(root), probe_dataset="X"),
                            input_sha256=baseline.file_sha256(edges), manifest_sha256=baseline.file_sha256(manifest),
                            graph_guard_policy={})
            (benchmark / "protocol.json").write_text(json.dumps(protocol))
            target = root / "result"
            with patch.object(baseline, "group_guard_policy", return_value={}), patch.object(
                    baseline, "artifact_status", return_value=dict(verified=False, reason="stale")):
                with self.assertRaisesRegex(ValueError, "Clean baseline comparison blocked"):
                    baseline.main(["--benchmark-dir", str(benchmark), "--out-dir", str(target)])
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
