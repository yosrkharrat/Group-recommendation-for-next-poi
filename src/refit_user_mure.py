"""Refit MuRE on every audited training-graph edge for stage-5 user tokens.

Use the benchmark's fixed hyperparameters and median validation-selected epoch.
No benchmark test scores or preference labels enter refitting.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from group_outing_guard import file_sha256
from user_graph_bench import adjacency, project_graph
from user_graph_relational import train_relational


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", default="outputs/user_graph_euclidean_v2_full")
    parser.add_argument("--out-dir", default="data/social_graph/LLMGPR/mure")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    benchmark, out = Path(args.benchmark_dir), Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Use an empty output directory: {out}")
    protocol = json.loads((benchmark / "protocol.json").read_text())
    selection = json.loads((benchmark / "selection.json").read_text())
    if protocol["config"]["smoke"] or selection["graph_diagnostic_winner"] != "mure":
        raise ValueError("Refit requires a completed, non-smoke comparison selecting MuRE")
    cfg = SimpleNamespace(**protocol["config"])
    social = json.loads(Path(cfg.manifest).read_text())
    graph_hash = file_sha256(cfg.edges)
    if (graph_hash != protocol["input_sha256"] or graph_hash != social.get("social_edges_sha256")
            or file_sha256(cfg.manifest) != protocol["manifest_sha256"]):
        raise ValueError("Social graph changed since model selection; rerun the comparison")
    epochs = []
    for seed in cfg.seeds:
        result = json.loads((benchmark / f"mure_s{seed}" / "results.json").read_text())
        if result["model"] != "mure" or result["seed"] != seed:
            raise ValueError("MuRE training-run identity mismatch")
        epochs.append(result["best_epoch"])
    cfg.epochs = max(1, int(median(epochs)))
    cfg.device = args.device
    torch.set_num_threads(cfg.threads)
    edges = project_graph(pd.read_csv(cfg.edges), cfg.relations)
    users = np.sort(np.unique(edges[["u1", "u2"]].to_numpy()))
    pairs = edges[["u1", "u2"]].drop_duplicates().to_numpy()
    graph, _ = adjacency(edges, pairs, users)
    # Fixed first training seed, never selected by its test performance.
    seed = cfg.seeds[0]
    vectors, training, _, _ = train_relational("mure", graph, edges, pairs, users, None, seed, cfg)
    out.mkdir(parents=True, exist_ok=True)
    name = f"user_mure_{social['dataset']}"
    embedding, ids = out / f"{name}.npy", out / f"{name}_ids.npy"
    np.save(embedding, vectors); np.save(ids, users)
    manifest = dict(version="mure-user-artifact-v1", model="mure", dataset=social["dataset"],
                    full_training_graph=True, relations=cfg.relations, seed=seed, epochs=cfg.epochs,
                    epoch_rule="median validation-selected epoch across benchmark seeds",
                    embedding_sha256=file_sha256(embedding), user_ids_file=ids.name,
                    user_ids_sha256=file_sha256(ids), n_users=len(users), dim=cfg.dim, n_pairs=len(pairs),
                    social_edges_sha256=graph_hash, guard_policy=social["config"]["guard_policy"],
                    benchmark_protocol_sha256=file_sha256(benchmark / "protocol.json"),
                    sources={p: file_sha256(Path(__file__).with_name(p)) for p in
                             ("refit_user_mure.py", "user_graph_relational.py")}, training=training)
    Path(str(embedding) + ".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Stage-5 MuRE artifact: {embedding} ({len(users)} users; all {len(pairs)} training pairs)")


if __name__ == "__main__":
    main()
