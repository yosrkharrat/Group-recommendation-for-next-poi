"""MuRE token loading, actual notebook routing, gradients and checkpoint round trips."""
import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from group_outing_guard import file_sha256
from mure_user_tokens import load_mure_features, MureUserTokens, user_token_checkpoint, restore_user_tokens


class UserTokenTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.edges = self.root / "edges.csv"
        self.edges.write_text("u1,u2,relation,weight\n1,3,FRIEND_OF,1\n")
        self.social = self.root / "social.json"
        self.social.write_text(json.dumps(dict(dataset="X", social_edges_sha256=file_sha256(self.edges),
                                               config=dict(guard_policy={}))))
        self.path = self.root / "users.npy"
        self.ids = self.root / "ids.npy"
        np.save(self.path, np.array([[1., 4.], [3., 0.]], dtype=np.float32))
        np.save(self.ids, np.array([1, 3]))
        self.meta = dict(version="mure-user-artifact-v1", model="mure", dataset="X",
                         full_training_graph=True, n_users=2, dim=2, guard_policy={},
                         social_edges_sha256=file_sha256(self.edges), user_ids_file="ids.npy",
                         embedding_sha256=file_sha256(self.path), user_ids_sha256=file_sha256(self.ids))
        self.write_meta()

    def tearDown(self):
        self.temp.cleanup()

    def write_meta(self):
        Path(str(self.path) + ".manifest.json").write_text(json.dumps(self.meta))

    def load(self):
        return load_mure_features(self.path, 5, self.edges, self.social, expected_policy={})

    def module(self):
        features, known, identity = self.load()
        return MureUserTokens(features, known, torch.zeros(4), torch.ones(4) * .2, identity)

    def test_id_mapping_and_missing_users(self):
        features, known, _ = self.load()
        self.assertEqual(known.tolist(), [False, True, False, True, False])
        np.testing.assert_allclose(features[[1, 3]].numpy(), [[-1., 1.], [1., -1.]])
        self.assertTrue(torch.equal(features[[0, 2, 4]], torch.zeros(3, 2)))

    def test_refuses_benchmark_split_artifacts(self):
        self.meta["full_training_graph"] = False; self.write_meta()
        with self.assertRaisesRegex(ValueError, "full-training-graph"):
            self.load()

    def test_refuses_modified_source_vectors(self):
        np.save(self.path, np.zeros((2, 2)))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.load()

    def test_refuses_changed_policy(self):
        with self.assertRaisesRegex(ValueError, "different outing guard"):
            load_mure_features(self.path, 5, self.edges, self.social, expected_policy={"different": True})

    def test_refuses_duplicate_ids(self):
        np.save(self.ids, np.array([1, 1])); self.meta["user_ids_sha256"] = file_sha256(self.ids); self.write_meta()
        with self.assertRaisesRegex(ValueError, "Invalid MuRE"):
            self.load()

    def test_artifact_identity_ignores_refit_timing(self):
        _, _, before = self.load()
        self.meta["training"] = dict(train_seconds=123.); self.write_meta()
        self.assertEqual(before, self.load()[2])

    def test_projection_and_fallback_train_without_changing_mure(self):
        module = self.module()
        source = module.features.clone()
        old_weight, old_unknown = module.projection.weight.detach().clone(), module.unknown.detach().clone()
        output = module(torch.tensor([1, 0, 2]))
        torch.testing.assert_close(output[1], output[2])
        loss = output[0].square().sum() + output[1].sum()
        loss.backward()
        self.assertIsNone(module.features.grad)
        optimizer = torch.optim.AdamW(module.parameters(), lr=.1); optimizer.step()
        self.assertFalse(torch.equal(old_weight, module.projection.weight))
        self.assertFalse(torch.equal(old_unknown, module.unknown))
        torch.testing.assert_close(source, module.features, rtol=0, atol=0)

    def test_checkpoint_roundtrip_and_identity_guards(self):
        module = self.module()
        file = self.root / "checkpoint.pt"
        torch.save(user_token_checkpoint(module), file)
        restored = self.module()
        restore_user_tokens(restored, torch.load(file, weights_only=True))
        torch.testing.assert_close(module(torch.arange(5)), restored(torch.arange(5)), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            restore_user_tokens(restored, None)
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            restore_user_tokens(None, user_token_checkpoint(module))
        restored.artifact_sha256 = "other"
        with self.assertRaisesRegex(ValueError, "different MuRE"):
            restore_user_tokens(restored, user_token_checkpoint(module))
        restore_user_tokens(None, None)

    def test_full_graph_refit_uses_validation_epoch_and_exports_loadable_artifact(self):
        from refit_user_mure import main as refit
        benchmark = self.root / "benchmark"; benchmark.mkdir()
        cfg = dict(smoke=False, seeds=[42, 43, 44], edges=str(self.edges), manifest=str(self.social),
                   threads=1, relations="both", dim=2, epochs=10, pairs_per_epoch=16,
                   batch_size=8, negatives=2, lr=.01, relational_l2=1e-4, device="cpu")
        (benchmark / "protocol.json").write_text(json.dumps(dict(config=cfg,
            input_sha256=file_sha256(self.edges), manifest_sha256=file_sha256(self.social))))
        (benchmark / "selection.json").write_text(json.dumps(dict(graph_diagnostic_winner="mure")))
        for seed, epoch in zip(cfg["seeds"], [1, 2, 3]):
            folder = benchmark / f"mure_s{seed}"; folder.mkdir()
            # No test results or preference labels are needed for refitting.
            (folder / "results.json").write_text(json.dumps(dict(model="mure", seed=seed, best_epoch=epoch)))
        out = self.root / "refitted"
        refit(["--benchmark-dir", str(benchmark), "--out-dir", str(out)])
        path = out / "user_mure_X.npy"
        meta = json.loads(Path(str(path) + ".manifest.json").read_text())
        self.assertTrue(meta["full_training_graph"])
        self.assertEqual(meta["n_pairs"], 1)
        self.assertEqual(meta["epochs"], 2)
        self.assertEqual(meta["seed"], 42)
        features, known, _ = load_mure_features(path, 5, self.edges, self.social, {})
        self.assertEqual(known.tolist(), [False, True, False, True, False])
        self.assertTrue(torch.isfinite(features).all())

    def test_actual_notebook_routing_optimizer_and_checkpoint(self):
        notebook = json.loads((ROOT / "notebooks/stage5_lbsn_finetune.ipynb").read_text(encoding="utf-8"))
        class Backbone(nn.Module):
            def __init__(self):
                super().__init__(); self.embedding = nn.Embedding(20, 4)
                self.embedding.weight.requires_grad_(False)
                self.config = type("Config", (), dict(hidden_size=4))()
            def get_input_embeddings(self):
                return self.embedding
            def save_pretrained(self, directory):
                pass
        model = Backbone()
        text_row = model.embedding.weight[2].detach().clone()
        features, known, identity = self.load()
        context = dict(torch=torch, model=model, N_POI=3, N_USER=5, POI_ID_START=10, POI_ID_END=12,
                       USER_ID_START=13, USER_ID_END=17, compute_dtype=torch.float32,
                       USE_CURVATURE_ALIGNMENT=True, USE_USER_TOKENS=True,
                       inj_aligned=torch.arange(12, dtype=torch.float32).reshape(3, 4),
                       _mure_features=features, _mure_known=known, _mure_artifact_id=identity,
                       SCORING_MODE="both", PROJ_HIDDEN=None)
        exec("".join(notebook["cells"][29]["source"]), context)
        exec("".join(notebook["cells"][32]["source"]), context)
        user, poi = context["W_USER"], context["W_POI"]
        tokens = torch.tensor([[2, 10, 14, 13]])
        output = model.embedding(tokens)
        torch.testing.assert_close(output[0, 0], text_row)
        torch.testing.assert_close(output[0, 1], context["inj_aligned"][0])
        torch.testing.assert_close(output[0, 2], user(torch.tensor(1)))
        self.assertFalse(poi.weight.requires_grad)
        head_parameters = [p for m in context["_head_modules"] for p in m.parameters()]
        self.assertIn(id(user.projection.weight), {id(p) for p in head_parameters})
        before_poi = poi.weight.detach().clone()
        (output[0, 2].square().sum() + output[0, 3].sum()).backward()
        optimizer = torch.optim.AdamW(head_parameters, lr=.01); optimizer.step()
        torch.testing.assert_close(poi.weight, before_poi, rtol=0, atol=0)
        expected = model.embedding(tokens).detach().clone()
        context.update(os=__import__("os"), shutil=__import__("shutil"), opt=optimizer,
                       sched=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.),
                       set_peft_model_state_dict=lambda *a: None, load_safetensors=lambda *a: {},
                       _dev=lambda: torch.device("cpu"))
        tree = ast.parse("".join(notebook["cells"][38]["source"]))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("save_checkpoint", "_load_checkpoint_state")]
        exec(compile(ast.Module(body=functions, type_ignores=[]), "<notebook-checkpoints>", "exec"), context)
        context["save_checkpoint"](str(self.root / "saved"), 2, 0, .5)
        with torch.no_grad(): user.projection.weight.add_(3.)
        context["_load_checkpoint_state"](str(self.root / "saved"))
        torch.testing.assert_close(model.embedding(tokens), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
