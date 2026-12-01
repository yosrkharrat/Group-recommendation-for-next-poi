"""Frozen MuRE features -> trainable Euclidean projection -> <user_i> tokens.

Independent of POI vectors and their hyperbolic adapter. Missing social users
share a trainable fallback token; no POI-derived features are mixed in.
"""
import json
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from group_outing_guard import file_sha256


def load_mure_features(embedding_path, n_users, social_edges_path, social_manifest_path, expected_policy=None):
    path = Path(embedding_path)
    manifest_path = Path(str(path) + ".manifest.json")
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    social = json.loads(Path(social_manifest_path).read_text(encoding="utf-8"))
    graph_hash = file_sha256(social_edges_path)
    if (meta.get("version") != "mure-user-artifact-v1" or meta.get("model") != "mure"
            or meta.get("full_training_graph") is not True):
        raise ValueError("Expected full-training-graph MuRE artifact; benchmark split embeddings cannot be used")
    if (meta.get("dataset") != social.get("dataset") or meta.get("social_edges_sha256") != graph_hash
            or social.get("social_edges_sha256") != graph_hash
            or meta.get("guard_policy") != social["config"].get("guard_policy")):
        raise ValueError("MuRE user artifact does not match the current social graph/exclusion policy")
    if expected_policy is not None and meta["guard_policy"] != expected_policy:
        raise ValueError("MuRE user artifact uses a different outing guard from this run")
    ids_path = path.parent / meta["user_ids_file"]
    if file_sha256(path) != meta["embedding_sha256"] or file_sha256(ids_path) != meta["user_ids_sha256"]:
        raise ValueError("MuRE user vectors/ID mapping failed fingerprint validation")
    vectors, ids = np.load(path, allow_pickle=False), np.load(ids_path, allow_pickle=False)
    if (vectors.ndim != 2 or vectors.shape != (meta["n_users"], meta["dim"])
            or ids.ndim != 1 or len(ids) != len(vectors) or not np.issubdtype(ids.dtype, np.integer)
            or len(set(ids.tolist())) != len(ids) or (ids < 0).any() or (ids >= n_users).any()
            or not np.isfinite(vectors).all()):
        raise ValueError("Invalid MuRE user vector shape, IDs or numeric values")
    mean, std = vectors.mean(0), vectors.std(0).clip(1e-6)
    features = np.zeros((n_users, vectors.shape[1]), dtype=np.float32)
    features[ids] = (vectors - mean) / std
    known = np.zeros(n_users, dtype=bool); known[ids] = True
    # Runtime/timing metadata may change on a deterministic refit; source identity must not.
    identity = {key: meta[key] for key in ("version", "model", "dataset", "embedding_sha256",
                                         "user_ids_sha256", "social_edges_sha256", "guard_policy")}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return torch.from_numpy(features), torch.from_numpy(known), identity_hash


class MureUserTokens(nn.Module):
    def __init__(self, features, known, target_mean, target_std, artifact_sha256):
        super().__init__()
        target_mean = target_mean.detach().float().cpu()
        target_std = target_std.detach().float().cpu()
        self.register_buffer("features", features.detach().float().cpu().clone())
        self.register_buffer("known", known.detach().bool().cpu().clone())
        self.artifact_sha256 = artifact_sha256
        self.projection = nn.Linear(features.shape[1], target_mean.numel())
        self.unknown = nn.Parameter(target_mean.detach().float().clone())
        with torch.no_grad():
            self.projection.weight.normal_(std=1 / math.sqrt(features.shape[1]))
            self.projection.weight.mul_(target_std.detach().float().clamp_min(1e-5)[:, None])
            self.projection.bias.copy_(target_mean.detach().float())

    def forward(self, user_ids):
        projected = self.projection(F.embedding(user_ids, self.features))
        return torch.where(self.known[user_ids, None], projected, self.unknown)


def user_token_checkpoint(module):
    return None if module is None else dict(artifact_sha256=module.artifact_sha256, state_dict=module.state_dict())


def restore_user_tokens(module, checkpoint):
    if module is None and checkpoint is None:
        return
    if module is None or checkpoint is None:
        raise ValueError("Checkpoint user-token configuration differs; use a new run directory for MuRE tokens")
    if checkpoint["artifact_sha256"] != module.artifact_sha256:
        raise ValueError("Checkpoint uses a different MuRE user artifact")
    module.load_state_dict(checkpoint["state_dict"])
