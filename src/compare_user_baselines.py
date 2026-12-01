"""Compare existing POI-derived user signatures with a saved user-graph benchmark.

Default: require POI artifact provenance matching the benchmark's exclusions.
--historical-diagnostic permits an explicitly INELIGIBLE legacy-artifact report;
it never installs artifacts, changes validation, or declares a replacement winner.
This evaluates 64-dimensional pre-LLM user vectors, not trained LLM user tokens.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from build_group_examples_llmgpr_match import load_individual
from group_outing_guard import file_sha256, validate_poi_artifacts, group_guard_policy
from hyperbolic_group import logmap0, geodesic_distance
from user_tokens import user_signatures, smooth_signatures, RELATIONS
from user_graph_bench import evaluate, score_metrics
from user_embedding_richness import geometric_diagnostics, structural_diagnostics, preference_probe


def training_edges_only(edges, training_pairs):
    allowed = set(map(tuple, np.sort(np.asarray(training_pairs), axis=1).tolist()))
    keep = [tuple(sorted((int(u), int(v)))) in allowed for u, v in edges[["u1", "u2"]].to_numpy()]
    return edges[keep].copy()


def legacy_vectors(train, poi_embeddings, user_ids, train_edges, smoothing="none", beta=1., top_k=10):
    """Use production aggregation and smoothing; keep original user-ID indexing."""
    n_users = max(int(train.user_id.max()), int(np.max(user_ids))) + 1
    sig, has = user_signatures(train, poi_embeddings, n_users, top_k=top_k, c=1.)
    sig, has, moved = smooth_signatures(sig, has, train_edges, RELATIONS[smoothing], beta=beta, c=1.)
    # Canonical tangent map gives the hyperbolic points Euclidean probe coordinates.
    # Cosine scores preserve directions; this does not reproduce the trained LLM adapter.
    rows = torch.as_tensor(user_ids, dtype=torch.long)
    ball = sig[rows]
    tangent = logmap0(ball, c=1.).numpy()
    return tangent, ball.numpy(), dict(n_user_rows=len(user_ids), with_history_or_smoothing=int(has[rows].sum()),
                                      n_moved_global=moved, smoothing=smoothing, beta=beta, top_k=top_k)


def native_hyperbolic_metrics(ball, queries):
    source, candidates = queries
    scores = []
    points = torch.as_tensor(ball, dtype=torch.float64)
    for start in range(0, len(source), 256):
        h = points[torch.as_tensor(source[start:start + 256])][:, None, :]
        t = points[torch.as_tensor(candidates[start:start + 256])]
        scores.append((-geodesic_distance(h, t, c=1.)).numpy())
    return score_metrics(np.concatenate(scores))


def artifact_status(embedding, expected_policy, metadata):
    try:
        provenance = validate_poi_artifacts(embedding, expected_policy, metadata)
        return dict(verified=True, provenance=provenance, reason=None)
    except (ValueError, FileNotFoundError, KeyError) as error:
        return dict(verified=False, provenance=None, reason=str(error))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", default="outputs/user_graph_euclidean_v2_full")
    parser.add_argument("--poi-embeddings", default="data/llmgpr/kg_poi/poi_hyperbolic_embs_LLMGPR_murp.npy")
    parser.add_argument("--out-dir", default="outputs/user_graph_old_method_comparison")
    parser.add_argument("--smoothing", nargs="+", choices=("none", "friends", "copresence", "both"),
                        default=["none", "copresence"])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--beta", type=float, default=1.)
    parser.add_argument("--historical-diagnostic", action="store_true")
    args = parser.parse_args(argv)
    if args.top_k < 1 or args.beta < 0 or len(set(args.smoothing)) != len(args.smoothing):
        parser.error("Need positive top-k, nonnegative beta and distinct smoothing settings")
    torch.set_num_threads(1)
    benchmark, root = Path(args.benchmark_dir), Path(args.out_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Use a new, empty output directory: {root}")
    protocol = json.loads((benchmark / "protocol.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**protocol["config"])
    if cfg.skip_preference_probe:
        raise ValueError("Benchmark must include a saved preference probe")
    if protocol["input_sha256"] != file_sha256(cfg.edges) or protocol["manifest_sha256"] != file_sha256(cfg.manifest):
        raise ValueError("Social graph/manifest changed since the benchmark")
    expected_policy = group_guard_policy(cfg.probe_guard_sets)
    if expected_policy != protocol["graph_guard_policy"]:
        raise ValueError("Group exclusion policy changed since the benchmark")
    meta_path = Path(cfg.probe_data_dir) / f"poi_metadata_{cfg.probe_dataset}.csv"
    status = artifact_status(args.poi_embeddings, expected_policy, meta_path)
    if not status["verified"] and not args.historical_diagnostic:
        raise ValueError("Clean baseline comparison blocked: " + status["reason"] +
                         " Historical diagnostic requires --historical-diagnostic and is not eligible for model selection.")
    probe_protocol = json.loads((benchmark / "preference_probe_protocol.json").read_text(encoding="utf-8"))
    for path, digest in probe_protocol["fingerprints"].items():
        if file_sha256(path) != digest:
            raise ValueError(f"Preference input changed since benchmark: {path}")
    users = np.load(benchmark / "user_ids.npy")
    saved = np.load(benchmark / "split_and_candidates.npz")
    saved_probe = np.load(benchmark / "preference_probe_labels_and_split.npz")
    labels = {part: saved_probe[f"{part}_labels"] for part in ("train", "val", "test")}
    probe_split = {part: saved_probe[part] for part in ("train", "val", "test")}
    # Keep identical row population, active-user mask, probe partition and candidates.
    sample_run = benchmark / f"{cfg.models[0]}_s{cfg.seeds[0]}"
    active = np.load(sample_run / "has_train_neighbours.npy")
    from user_graph_bench import project_graph, adjacency
    edges = project_graph(pd.read_csv(cfg.edges), cfg.relations)
    graph, _ = adjacency(edges, saved["train"], users)
    train_edges = training_edges_only(edges, saved["train"])
    frame, removed = load_individual(cfg.probe_data_dir, cfg.probe_dataset, "remove",
                                     cfg.probe_guard_sets, cfg.probe_train_sets)
    train = frame[frame.orig_split == "train"]
    embeddings = np.load(args.poi_embeddings, allow_pickle=False)
    meta = pd.read_csv(meta_path)
    if embeddings.ndim != 2 or len(embeddings) != len(meta) or embeddings.shape[1] != cfg.dim:
        raise ValueError("POI artifact must match metadata row count and benchmark vector dimension")
    if not np.isfinite(embeddings).all() or (np.linalg.norm(embeddings, axis=1) >= 1).any():
        raise ValueError("Expected finite c=1 Poincare-ball POI embeddings")
    root.mkdir(parents=True, exist_ok=True)
    provenance = dict(version="legacy-user-baseline-v1", eligible_for_clean_comparison=status["verified"],
                      historical_diagnostic=not status["verified"], poi_artifact_validation=status,
                      poi_embedding_sha256=file_sha256(args.poi_embeddings), config=vars(args),
                      sources={name: file_sha256(Path(__file__).with_name(name)) for name in
                               ("compare_user_baselines.py", "user_tokens.py", "user_embedding_richness.py")},
                      benchmark_protocol_sha256=file_sha256(benchmark / "protocol.json"),
                      removed_checkins=removed, n_seed_artifacts=1, baseline_std=None,
                      representation="pre-LLM weighted hyperbolic midpoint; tangent coordinates for shared probe/cosine",
                      comparison_scope="same tasks/population; legacy also uses POI KG and train histories; new encoders are social-graph-only",
                      excluded_claims=["trained LLM user-token comparison", "causal geometry comparison", "group next-POI replacement winner"],
                      note="A single fixed POI artifact is deterministic; it is not three independent training seeds.")
    (root / "protocol.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    baseline_rows = []
    for smoothing in args.smoothing:
        name = "poi_signature" + (f"_{smoothing}" if smoothing != "none" else "")
        tangent, ball, info = legacy_vectors(train, embeddings, users, train_edges, smoothing, args.beta, args.top_k)
        queries = {part: (saved[f"{part}_sources"], saved[f"{part}_candidates"]) for part in ("val", "test")}
        common = {part: evaluate(tangent, q) for part, q in queries.items()}
        native = {part: native_hyperbolic_metrics(ball, q) for part, q in queries.items()}
        warm = {}
        for part, q in queries.items():
            mask = active[q[0]] & active[q[1][:, 0]]
            warm[part] = evaluate(tangent, (q[0][mask], q[1][mask]))
        probe = preference_probe(tangent, labels, probe_split, probe_protocol["classes"], probe_protocol["ridge_alpha"])
        richness = dict(**geometric_diagnostics(tangent, active), **structural_diagnostics(tangent, graph, active))
        folder = root / name; folder.mkdir()
        np.save(folder / "user_embeddings_tangent.npy", tangent)
        np.save(folder / "user_embeddings_ball.npy", ball)
        result = dict(model=name, info=info, common_cosine=common, native_hyperbolic=native,
                      warm_endpoints_only=warm, preference_probe=probe, representation_diagnostics=richness,
                      eligible_for_clean_comparison=status["verified"])
        (folder / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        baseline_rows.append(dict(model=name, family="legacy_poi_derived", n_artifacts=1,
                                  eligible_for_clean_comparison=status["verified"],
                                  **{f"{part}_ap": common[part]["ap"] for part in ("val", "test")},
                                  **{f"probe_{part}_macro_f1": probe[part]["macro_f1"] for part in ("val", "test")},
                                  effective_rank=richness["effective_rank"], val_ap_std=np.nan,
                                  probe_val_macro_f1_std=np.nan))
    baseline_frame = pd.DataFrame(baseline_rows)
    baseline_frame.to_csv(root / "legacy_baselines.csv", index=False)
    new = pd.read_csv(benchmark / "summary.csv").merge(pd.read_csv(benchmark / "richness_summary.csv"), on=["model", "n_seeds"])
    columns = ["model", "val_ap", "val_ap_std", "test_ap", "probe_val_macro_f1", "probe_val_macro_f1_std",
               "probe_test_macro_f1", "effective_rank"]
    new = new[columns].assign(family="euclidean_social", n_artifacts=len(cfg.seeds), eligible_for_clean_comparison=True)
    combined = pd.concat([baseline_frame, new], ignore_index=True)
    combined.to_csv(root / "comparison.csv", index=False)
    selection = dict(replacement_winner=None, eligible_for_clean_comparison=status["verified"],
                     reason="Historical upstream artifact not verified" if not status["verified"] else
                            "Different input information and one fixed legacy artifact; downstream recommendation comparison remains required")
    (root / "assessment.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(combined[["model", "val_ap", "probe_val_macro_f1", "eligible_for_clean_comparison"]].to_string(index=False))
    print("Historical diagnostic only; no replacement winner." if not status["verified"] else "Pre-LLM baseline diagnostics completed.")


if __name__ == "__main__":
    main()
