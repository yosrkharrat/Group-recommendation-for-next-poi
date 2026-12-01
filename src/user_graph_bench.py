"""Euclidean user-graph benchmark with relational models and representation probes.

Models share the pair split, exported-vector cosine decoder, candidates,
dimensions and seeds. Walk models use weighted undirected adjacency; relational
models retain FRIEND_OF/CO_PRESENT labels. Both relations of a pair stay in one
split. No POI embeddings or preference labels enter embedding training. A separate
linear probe measures future category information, not next-POI/LLM performance.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from group_outing_guard import file_sha256
from kge_seed_summary import seed_statistics

WALK_MODELS = ("deepwalk", "node2vec", "line1")
RELATIONAL_MODELS = ("mure", "distmult", "rescal")
MODELS = WALK_MODELS + RELATIONAL_MODELS
METRICS = ["val_auc", "val_ap", "test_auc", "test_ap", "test_mrr", "test_hits1",
           "test_hits5", "test_hits10", "train_seconds"]
RELATIONS = {"friends": ["FRIEND_OF"], "copresence": ["CO_PRESENT"],
             "both": ["FRIEND_OF", "CO_PRESENT"]}


def project_graph(edges, relation="both"):
    """Canonical pairs; co-presence median scaling matches user_tokens.py.

    Scaling is fitted later on the training partition only.
    """
    required = {"u1", "u2", "relation", "weight"}
    if not required.issubset(edges.columns):
        raise ValueError(f"Missing edge columns: {sorted(required - set(edges.columns))}")
    edges = edges[edges.relation.isin(RELATIONS[relation])].copy()
    for col in ("u1", "u2"):
        values = pd.to_numeric(edges[col], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
            raise ValueError("User IDs must be nonnegative integers")
        edges[col] = values.astype(np.int64)
    if (edges.u1 == edges.u2).any():
        raise ValueError("Self loops are not supported")
    endpoints = np.sort(edges[["u1", "u2"]].to_numpy(), axis=1)
    edges["u1"], edges["u2"] = endpoints[:, 0], endpoints[:, 1]
    if edges.duplicated(["u1", "u2", "relation"]).any():
        raise ValueError("Duplicate pair/relation rows (including reverse copies)")
    edges["weight"] = pd.to_numeric(edges.weight, errors="raise")
    if not np.isfinite(edges.weight).all() or (edges.weight <= 0).any():
        raise ValueError("Edge weights must be positive and finite")
    if edges.empty:
        raise ValueError("No edges for selected relations")
    return edges.sort_values(["u1", "u2", "relation"]).reset_index(drop=True)


def split_pairs(edges, seed=42, val_frac=.1, test_frac=.1):
    if not 0 < val_frac < 1 or not 0 < test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("Need positive validation/test fractions summing to less than one")
    pairs = edges[["u1", "u2"]].drop_duplicates().to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    nv, nt = max(1, int(len(pairs) * val_frac)), max(1, int(len(pairs) * test_frac))
    if nv + nt >= len(pairs):
        raise ValueError("Not enough user pairs for train/validation/test")
    return dict(train=pairs[order[nv + nt:]], val=pairs[order[:nv]], test=pairs[order[nv:nv + nt]])


def adjacency(edges, train_pairs, user_ids):
    """Only training edges supply transition probabilities and normalization."""
    index = {int(user): i for i, user in enumerate(user_ids)}
    allowed = set(map(tuple, train_pairs.tolist()))
    train = edges[[tuple(pair) in allowed for pair in edges[["u1", "u2"]].to_numpy()]].copy()
    co = train.relation == "CO_PRESENT"
    median = float(train.loc[co, "weight"].median()) if co.any() else 1.0
    train["scaled"] = 1.0
    train.loc[co, "scaled"] = train.loc[co, "weight"] / median
    weights = train.groupby(["u1", "u2"])["scaled"].sum()
    graph = [dict() for _ in user_ids]
    for (u, v), weight in weights.items():
        u, v = index[int(u)], index[int(v)]
        graph[u][v] = graph[v][u] = float(weight)
    return graph, median


def evaluation_queries(positives, all_pairs, user_ids, n_neg, rng):
    """Positive target plus fixed, distinct non-neighbours of its query user.

    Both orientations are evaluated. All observed graph edges are excluded from
    negative candidates. Unknown pairs are unobserved negatives, not proven non-ties.
    """
    if n_neg < 1:
        raise ValueError("Need at least one evaluation negative")
    index = {int(user): i for i, user in enumerate(user_ids)}
    blocked = [set([i]) for i in range(len(user_ids))]
    for u, v in all_pairs:
        u, v = index[int(u)], index[int(v)]
        blocked[u].add(v); blocked[v].add(u)
    queries, candidates = [], []
    for left, right in positives:
        for u, target in ((left, right), (right, left)):
            u, target = index[int(u)], index[int(target)]
            available = np.array([v for v in range(len(user_ids)) if v not in blocked[u]])
            if len(available) < n_neg:
                raise ValueError(f"User {user_ids[u]} has fewer than {n_neg} non-neighbours")
            queries.append(u)
            candidates.append(np.r_[target, rng.choice(available, n_neg, replace=False)])
    return np.asarray(queries, dtype=np.int64), np.asarray(candidates, dtype=np.int64)


def binary_metrics(labels, scores):
    labels, scores = np.asarray(labels, dtype=bool), np.asarray(scores, dtype=float)
    n_pos = int(labels.sum()); n_neg = len(labels) - n_pos
    if not n_pos or not n_neg or not np.isfinite(scores).all():
        raise ValueError("AUC/AP need finite scores and both positive and negative labels")
    auc = (rankdata(scores)[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    order = np.argsort(-scores, kind="stable")
    y, score = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(score[:-1] != score[1:]), len(score) - 1]
    tp = np.cumsum(y)[ends]
    ap = np.sum(np.diff(np.r_[0, tp]) / n_pos * tp / (ends + 1))
    return dict(auc=float(auc), ap=float(ap))


def evaluate(embeddings, queries):
    source, targets = queries
    z = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    scores = np.einsum("nd,nkd->nk", z[source], z[targets])
    return score_metrics(scores)


def score_metrics(scores):
    labels = np.zeros(scores.shape, dtype=bool); labels[:, 0] = True
    result = binary_metrics(labels.ravel(), scores.ravel())
    # Average tie rank; zero vectors do not get optimistic first place.
    rank = 1 + (scores > scores[:, :1]).sum(1) + ((scores == scores[:, :1]).sum(1) - 1) / 2
    result.update(mrr=float(np.mean(1 / rank)), n_queries=len(scores),
                  **{f"hits{k}": float(np.mean(rank <= k)) for k in (1, 5, 10)})
    return result


def heuristic_scores(graph, queries):
    """Common-neighbour baseline computed strictly from training adjacency."""
    source, targets = queries
    scores = np.zeros(targets.shape, dtype=float)
    for i, u in enumerate(source):
        neighbours = set(graph[u])
        for j, v in enumerate(targets[i]):
            scores[i, j] = len(neighbours.intersection(graph[v]))
    return score_metrics(scores)


def walk_pairs(graph, rng, walks=5, length=20, window=5, p=1., q=1.):
    """Weighted second-order walks; p=q=1 is the DeepWalk-SGNS variant."""
    if p <= 0 or q <= 0:
        raise ValueError("node2vec p and q must be positive")
    pairs = []
    active = [u for u, neighbours in enumerate(graph) if neighbours]
    for _ in range(walks):
        for start in rng.permutation(active):
            walk = [int(start)]
            for _ in range(length - 1):
                current = walk[-1]
                nodes = np.fromiter(graph[current], dtype=np.int64)
                weight = np.array(list(graph[current].values()), dtype=float)
                if len(walk) > 1:
                    previous = walk[-2]
                    weight *= [1 / p if v == previous else 1 if v in graph[previous] else 1 / q
                               for v in nodes]
                walk.append(int(rng.choice(nodes, p=weight / weight.sum())))
            for i, u in enumerate(walk):
                pairs.extend((u, walk[j]) for j in range(max(0, i - window), min(len(walk), i + window + 1))
                             if j != i and walk[j] != u)
    if not pairs:
        raise ValueError("Walks produced no context pairs")
    return np.asarray(pairs, dtype=np.int64)


def train_model(name, graph, val_queries, seed, args):
    import torch
    import torch.nn.functional as F

    if name not in WALK_MODELS:
        raise ValueError("Use train_relational for relation-aware encoders")
    started = time.time()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(args.device)
    n = len(graph)
    active = np.array([bool(neighbours) for neighbours in graph])
    degree = np.array([sum(neighbours.values()) for neighbours in graph])
    noise = torch.tensor(degree ** .75 / (degree ** .75).sum(), dtype=torch.float32)
    # Separate local generator for shuffling, edge sampling and negative sampling.
    generator = torch.Generator().manual_seed(seed)
    source = torch.nn.Embedding(n, args.dim, sparse=True, device=device)
    torch.nn.init.uniform_(source.weight, -0.5 / args.dim, 0.5 / args.dim)
    context = source if name == "line1" else torch.nn.Embedding(n, args.dim, sparse=True, device=device)
    if context is not source:
        torch.nn.init.zeros_(context.weight)
    parameters = list(source.parameters()) + ([] if context is source else list(context.parameters()))
    opt = torch.optim.SparseAdam(parameters, lr=args.lr)
    if name == "line1":
        pairs = np.array([(u, v) for u, nb in enumerate(graph) for v in nb], dtype=np.int64)
        weights = torch.tensor([graph[u][v] for u, v in pairs], dtype=torch.float32)
    else:
        pairs = walk_pairs(graph, rng, args.walks, args.walk_length, args.window,
                           args.p if name == "node2vec" else 1., args.q if name == "node2vec" else 1.)
    pair_tensor = torch.from_numpy(pairs)
    best, best_epoch, best_weights, history = -1., 0, None, []
    for epoch in range(1, args.epochs + 1):
        if name == "line1":
            order = torch.multinomial(weights, args.pairs_per_epoch, replacement=True, generator=generator)
        else:
            order = torch.randint(len(pairs), (args.pairs_per_epoch,), generator=generator)
        total = 0.
        for start in range(0, len(order), args.batch_size):
            batch = pair_tensor[order[start:start + args.batch_size]].to(device)
            neg = torch.multinomial(noise, len(batch) * args.negatives, replacement=True,
                                    generator=generator).reshape(len(batch), args.negatives).to(device)
            h = source(batch[:, 0])
            positive = (h * context(batch[:, 1])).sum(-1)
            negative = (h[:, None, :] * context(neg)).sum(-1)
            loss = -F.logsigmoid(positive).mean() - F.logsigmoid(-negative).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss.detach()) * len(batch)
        z = source.weight.detach().cpu().numpy().copy(); z[~active] = 0.
        val = evaluate(z, val_queries)
        history.append(dict(epoch=epoch, loss=total / len(order), val_auc=val["auc"], val_ap=val["ap"]))
        if val["ap"] > best:
            best, best_epoch, best_weights = val["ap"], epoch, copy.deepcopy(z)
        print(f"{name} seed={seed} epoch={epoch} loss={total / len(order):.4f} val_AP={val['ap']:.4f}", flush=True)
    return best_weights, dict(best_epoch=best_epoch, history=history,
                             train_seconds=time.time() - started, n_parameters=sum(p.numel() for p in parameters))


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", default="data/social_graph/LLMGPR/social_edges_LLMGPR.csv")
    parser.add_argument("--manifest", default="data/social_graph/LLMGPR/social_graph_manifest_LLMGPR.json")
    parser.add_argument("--out-dir", default="outputs/user_graph_comparison")
    parser.add_argument("--relations", choices=RELATIONS, default="both")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=.1)
    parser.add_argument("--test-frac", type=float, default=.1)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--pairs-per-epoch", type=int, default=100000)
    parser.add_argument("--negatives", type=int, default=5)
    parser.add_argument("--eval-negatives", type=int, default=50)
    parser.add_argument("--lr", type=float, default=.01)
    parser.add_argument("--walks", type=int, default=5)
    parser.add_argument("--walk-length", type=int, default=20)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--p", type=float, default=1.)
    parser.add_argument("--q", type=float, default=.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--relational-l2", type=float, default=1e-4)
    parser.add_argument("--skip-preference-probe", action="store_true", help="only graph/geometry diagnostics")
    parser.add_argument("--probe-data-dir", default="data/llmgpr")
    parser.add_argument("--probe-dataset", default="LLMGPR")
    parser.add_argument("--probe-ridge", type=float, default=1.)
    parser.add_argument("--probe-guard-sets", nargs="*", default=["data/groups_llmgpr_match/LLMGPR_3CITY", "data/groups_llmgpr_match/LLMGPR"])
    parser.add_argument("--probe-train-sets", nargs="*", default=["data/groups_llmgpr_match/LLMGPR_3CITY"])
    parser.add_argument("--smoke", action="store_true", help="reduced training budget, not publishable results")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        parser.error("Seeds and models must be unique")
    if any(getattr(args, key) < 1 for key in ("dim", "epochs", "batch_size", "pairs_per_epoch", "negatives",
                                             "eval_negatives", "walks", "window", "threads")):
        parser.error("Training counts and dimensions must be positive")
    if args.walk_length < 2 or args.p <= 0 or args.q <= 0 or args.lr <= 0:
        parser.error("Need walk-length >= 2 and positive p, q and learning rate")
    if args.probe_ridge <= 0 or args.relational_l2 < 0:
        parser.error("Need positive probe ridge and nonnegative relational L2")
    if args.smoke:
        args.epochs, args.pairs_per_epoch, args.walks, args.walk_length = 2, 2000, 1, 5
    return args


def main(argv=None):
    args = parse(argv)
    import torch
    from user_embedding_richness import (geometric_diagnostics, structural_diagnostics,
                                         load_preference_data, preference_probe)
    torch.set_num_threads(args.threads)
    root = Path(args.out_dir)
    # Prevent a smoke/config/model change from silently overwriting a comparison.
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Output directory is not empty; use a new directory: {root}")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if manifest.get("social_edges_sha256") != file_sha256(args.edges):
        raise ValueError("Social graph fingerprint mismatch; rebuild or select the matching manifest")
    if manifest.get("config", {}).get("friendship") != "old only":
        raise ValueError("Expected audited old-only friendship graph")
    audit = manifest.get("audit", {})
    if (audit.get("checkins_used_all_train") is not True or audit.get("friend_of_subset_of_old") is not True
            or audit.get("new_only_pairs_in_friend_of") != 0 or audit.get("heldout_repro_outings_left") != 0):
        raise ValueError("Social manifest must record passing train-only, friendship and outing audits")
    edges = project_graph(pd.read_csv(args.edges), args.relations)
    user_ids = np.sort(np.unique(edges[["u1", "u2"]].to_numpy()))
    split = split_pairs(edges, args.split_seed, args.val_frac, args.test_frac)
    graph, median = adjacency(edges, split["train"], user_ids)
    rng = np.random.default_rng(args.split_seed)
    all_pairs = edges[["u1", "u2"]].drop_duplicates().to_numpy()
    queries = {part: evaluation_queries(split[part], all_pairs, user_ids, args.eval_negatives, rng)
               for part in ("val", "test")}
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "user_ids.npy", user_ids)
    np.savez_compressed(root / "split_and_candidates.npz", **split,
                        **{f"{part}_{key}": query[i] for part, query in queries.items()
                           for i, key in enumerate(("sources", "candidates"))})
    active = np.array([bool(nb) for nb in graph])
    preference_data = None
    if not args.skip_preference_probe:
        labels, probe_split, classes, probe_provenance = load_preference_data(args, user_ids, active, manifest)
        preference_data = (labels, probe_split, classes)
        (root / "preference_probe_protocol.json").write_text(json.dumps(probe_provenance, indent=2), encoding="utf-8")
        np.savez_compressed(root / "preference_probe_labels_and_split.npz", **probe_split,
                            **{f"{part}_labels": np.asarray(np.where(pd.notna(values), values, ""), dtype=str)
                               for part, values in labels.items()})
    protocol = dict(version="user-graph-euclidean-v2", config=vars(args), geometry="euclidean",
                    source_sha256=file_sha256(__file__),
                    additional_sources={name: file_sha256(Path(__file__).with_name(name))
                                        for name in ("user_graph_relational.py", "user_embedding_richness.py")},
                    input_sha256=file_sha256(args.edges), manifest_sha256=file_sha256(args.manifest),
                    graph_guard_policy=manifest["config"].get("guard_policy"),
                    decoder="cosine similarity; average tie ranks", split="random unordered pairs, both orientations grouped",
                    evaluation="both query directions; fixed sampled unobserved non-neighbours; transductive graph-node universe",
                    category="graph-only link prediction, not next-POI or future-friendship forecasting",
                    positive_class_prevalence=1 / (args.eval_negatives + 1),
                    n_graph_users=len(user_ids), n_train_isolated=int((~active).sum()),
                    split_pairs={part: len(pairs) for part, pairs in split.items()},
                    copresence_train_weight_median=median,
                    warm_query_fraction={part: float(np.mean(active[q[0]] & active[q[1][:, 0]]))
                                         for part, q in queries.items()},
                    versions=dict(torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__))
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    heuristics = {part: heuristic_scores(graph, query) for part, query in queries.items()}
    (root / "common_neighbours_baseline.json").write_text(json.dumps(heuristics, indent=2), encoding="utf-8")
    random_controls = []
    for seed in args.seeds:
        z = np.random.default_rng(seed).normal(size=(len(graph), args.dim)).astype(np.float32)
        z[~active] = 0.
        control = dict(seed=seed, geometry=geometric_diagnostics(z, active),
                       val=evaluate(z, queries["val"]), test=evaluate(z, queries["test"]))
        if preference_data is not None:
            control["preference_probe"] = preference_probe(z, *preference_data, args.probe_ridge)
        random_controls.append(control)
    (root / "random_controls.json").write_text(json.dumps(random_controls, indent=2), encoding="utf-8")
    rows, richness_rows = [], []
    for model in args.models:
        for seed in args.seeds:
            native = None
            if model in RELATIONAL_MODELS:
                from user_graph_relational import train_relational, native_metrics
                z, training, relational_model, relations = train_relational(
                    model, graph, edges, split["train"], user_ids, queries["val"], seed, args)
                native = {part: native_metrics(relational_model, edges, split[part], queries[part], user_ids, relations, active)
                          for part in ("val", "test")}
            else:
                z, training = train_model(model, graph, queries["val"], seed, args)
            val, test = evaluate(z, queries["val"]), evaluate(z, queries["test"])
            warm = {}
            for part, query in queries.items():
                mask = active[query[0]] & active[query[1][:, 0]]
                warm[part] = evaluate(z, (query[0][mask], query[1][mask])) if mask.any() else None
            run_dir = root / f"{model}_s{seed}"; run_dir.mkdir()
            np.save(run_dir / "user_embeddings.npy", z)
            np.save(run_dir / "has_train_neighbours.npy", active)
            if native is not None:
                torch.save(relational_model.state_dict(), run_dir / "relational_model.pt")
                (run_dir / "relation_ids.json").write_text(json.dumps(relations, indent=2), encoding="utf-8")
            richness = dict(**geometric_diagnostics(z, active), **structural_diagnostics(z, graph, active))
            probe = preference_probe(z, *preference_data, args.probe_ridge) if preference_data is not None else None
            # Ranks/scores can be reconstructed exactly from saved vectors and candidates.
            result = dict(model=model, seed=seed, geometry="euclidean", val=val, test=test,
                          representation_diagnostics=richness, preference_probe=probe, native_relation_scores=native,
                          warm_endpoints_only=warm,
                          embedding_sha256=file_sha256(run_dir / "user_embeddings.npy"), **training)
            (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            richness_row = dict(model=model, seed=seed, **{key: richness[key] for key in
                                ("effective_rank", "effective_rank_fraction", "constant_dimension_fraction", "neighbour_recall_at10")})
            if probe is not None:
                richness_row.update({f"probe_{part}_{metric}": probe[part][metric] for part in ("val", "test")
                                     for metric in ("accuracy", "macro_f1", "balanced_accuracy", "mrr")})
            richness_rows.append(richness_row)
            rows.append(dict(model=model, seed=seed, train_seconds=training["train_seconds"],
                             **{f"val_{m}": val[m] for m in ("auc", "ap")},
                             **{f"test_{m}": test[m] for m in ("auc", "ap", "mrr", "hits1", "hits5", "hits10")}))
    frame = pd.DataFrame(rows)
    summary = seed_statistics(frame, METRICS, args.seeds)
    winner = summary["val_ap"].idxmax()
    frame.to_csv(root / "per_seed.csv", index=False)
    summary.to_csv(root / "summary.csv")
    richness_frame = pd.DataFrame(richness_rows)
    richness_frame.to_csv(root / "richness_per_seed.csv", index=False)
    richness_summary = seed_statistics(richness_frame, [c for c in richness_frame if c not in ("model", "seed")], args.seeds)
    richness_summary.to_csv(root / "richness_summary.csv")
    decision = dict(graph_diagnostic_winner=winner, rule="maximum mean validation AP over training seeds",
                    preference_probe_winner=richness_summary["probe_val_macro_f1"].idxmax() if preference_data is not None else None,
                    richness_rule="separate graph, collapse and held-out preference diagnostics; no composite score; rank alone is not semantic richness",
                    recommendation_winner=None, smoke=args.smoke, std_ddof=1,
                    downstream_status="requires learned projection/fusion and next-POI validation; not installed into stage 5",
                    per_model=json.loads(summary.reset_index().to_json(orient="records", double_precision=15)))
    (root / "selection.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(summary.round(4).to_string())
    print(f"Graph diagnostic winner: {winner}; output: {root}")


if __name__ == "__main__":
    main()
