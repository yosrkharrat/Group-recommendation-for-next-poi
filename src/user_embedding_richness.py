"""Explicit representation diagnostics; no single invented 'richness score'.

Geometry: centered covariance effective rank and constant dimensions.
Structure: training-neighbour recall@10 on common graph users.
Preferences: identical ridge probes fit on training histories of fit users,
then evaluated on disjoint users' validation/test dominant POI categories.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from group_outing_guard import file_sha256, group_guard_policy


def geometric_diagnostics(z, active):
    x = np.asarray(z[active], dtype=float)
    if len(x) < 2:
        raise ValueError("Need at least two active users for representation diagnostics")
    centered = x - x.mean(0)
    singular = np.linalg.svd(centered, compute_uv=False)
    variance = singular ** 2
    probabilities = variance / variance.sum() if variance.sum() > 0 else np.zeros_like(variance)
    nonzero = probabilities[probabilities > 0]
    effective = float(np.exp(-np.sum(nonzero * np.log(nonzero)))) if len(nonzero) else 0.
    norms = np.linalg.norm(x, axis=1)
    return dict(effective_rank=effective, effective_rank_fraction=effective / z.shape[1],
                constant_dimension_fraction=float(np.mean(centered.std(0) < 1e-8)),
                centered_total_variance=float(variance.sum() / (len(x) - 1)),
                mean_vector_norm=float(norms.mean()), n_active=len(x))


def nearest_neighbours(z, active, k=10):
    indices = np.flatnonzero(active)
    k = min(k, len(indices) - 1)
    if k < 1:
        raise ValueError("Need at least two active user vectors")
    x = np.asarray(z, dtype=float)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    neighbours = []
    for start in range(0, len(indices), 256):
        query = indices[start:start + 256]
        score = x[query] @ x[indices].T
        score[np.arange(len(query)), np.arange(start, start + len(query))] = -np.inf
        # Stable ties follow the shared user order.
        neighbours.append(indices[np.argsort(-score, axis=1, kind="stable")[:, :k]])
    return indices, np.concatenate(neighbours)


def structural_diagnostics(z, graph, active):
    users, neighbours = nearest_neighbours(z, active)
    recall = [len(set(row).intersection(graph[u])) / len(graph[u]) for u, row in zip(users, neighbours)]
    return dict(neighbour_recall_at10=float(np.mean(recall)), n_users=len(users))


def dominant_categories(frame, meta, user_ids):
    """Top-level metadata category, deterministic alphabetical ties, -1 if absent."""
    categories = meta.set_index("poi_idx")["category"].fillna("Unknown").astype(str).str.split(">").str[0].str.strip()
    rows = frame[["user_id", "poi_idx"]].copy()
    rows["category"] = rows.poi_idx.map(categories)
    rows = rows.dropna(subset=["category"])
    counts = rows.groupby(["user_id", "category"]).size().rename("count").reset_index()
    winners = counts.sort_values(["user_id", "count", "category"], ascending=[True, False, True]).drop_duplicates("user_id")
    return winners.set_index("user_id").category.reindex(user_ids).to_numpy()


def probe_partition(active, labels, seed):
    eligible = np.flatnonzero(active & pd.notna(labels["train"]))
    if len(eligible) < 10:
        raise ValueError("Preference probe needs at least ten active users with training histories")
    order = np.random.default_rng(seed).permutation(eligible)
    n_train, n_val = int(.7 * len(order)), max(1, int(.15 * len(order)))
    result = dict(train=order[:n_train], val=order[n_train:n_train + n_val], test=order[n_train + n_val:])
    for part in ("val", "test"):
        result[part] = result[part][pd.notna(labels[part][result[part]])]
        if len(result[part]) == 0:
            raise ValueError(f"No future category labels for probe {part} users")
    return result


def load_preference_data(args, user_ids, active, social_manifest):
    from build_group_examples_llmgpr_match import load_individual
    policy = group_guard_policy(args.probe_guard_sets)
    if policy != social_manifest["config"].get("guard_policy"):
        raise ValueError("Preference-probe exclusion policy differs from social graph; rebuild or select matching sets")
    frame, removed = load_individual(args.probe_data_dir, args.probe_dataset, "remove",
                                     args.probe_guard_sets, args.probe_train_sets)
    meta_path = Path(args.probe_data_dir) / f"poi_metadata_{args.probe_dataset}.csv"
    meta = pd.read_csv(meta_path)
    labels = {part: dominant_categories(frame[frame.orig_split == part], meta, user_ids)
              for part in ("train", "val", "test")}
    split = probe_partition(active, labels, args.split_seed)
    # Taxonomy vocabulary comes from metadata, never inferred from future labels.
    classes = sorted(meta.category.fillna("Unknown").astype(str).str.split(">").str[0].str.strip().unique())
    provenance = dict(target="dominant top-level POI category; train histories for fit users, future histories for disjoint eval users",
                      protocol="transductive graph embeddings, user-disjoint supervised probe; fixed ridge alpha",
                      labels_used_for_embedding_training=False, removed_checkins=removed,
                      classes=classes, ridge_alpha=args.probe_ridge,
                      n_users={part: len(rows) for part, rows in split.items()},
                      fingerprints={str(meta_path): file_sha256(meta_path),
                                    **{str(Path(args.probe_data_dir) / f"{part}_{args.probe_dataset}.csv"):
                                       file_sha256(Path(args.probe_data_dir) / f"{part}_{args.probe_dataset}.csv")
                                       for part in ("train", "val", "test")}})
    return labels, split, classes, provenance


def classification_metrics(truth, scores, classes):
    lookup = {name: i for i, name in enumerate(classes)}
    target = np.array([lookup[label] for label in truth])
    predicted = np.argmax(scores, axis=1)
    # A fixed taxonomy makes macro-F1 denominators identical across encoders.
    included = range(len(classes))
    f1 = []
    recall = []
    for category in included:
        tp = np.sum((predicted == category) & (target == category))
        fp = np.sum((predicted == category) & (target != category))
        fn = np.sum((predicted != category) & (target == category))
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
        if np.any(target == category):
            recall.append(tp / np.sum(target == category))
    # Reciprocal average tie rank; do not break ties in favour of target.
    gold = scores[np.arange(len(target)), target]
    rank = 1 + (scores > gold[:, None]).sum(1) + ((scores == gold[:, None]).sum(1) - 1) / 2
    return dict(accuracy=float(np.mean(predicted == target)), macro_f1=float(np.mean(f1)),
                balanced_accuracy=float(np.mean(recall)), mrr=float(np.mean(1 / rank)), n_users=len(target))


def preference_probe(z, labels, split, classes, alpha=1.):
    if alpha <= 0:
        raise ValueError("Ridge penalty must be positive")
    fit = np.asarray(z[split["train"]], dtype=float)
    mean, std = fit.mean(0), np.maximum(fit.std(0), 1e-8)
    # Only fit-user embeddings determine normalization and supervised parameters.
    x = (fit - mean) / std
    x = np.c_[x, np.ones(len(x))]
    lookup = {name: i for i, name in enumerate(classes)}
    y = np.eye(len(classes))[[lookup[label] for label in labels["train"][split["train"]]]]
    regularizer = np.eye(x.shape[1]) * alpha; regularizer[-1, -1] = 0.
    coefficients = np.linalg.solve(x.T @ x + regularizer, x.T @ y)
    prior = y.mean(0)
    result = {}
    for part in ("val", "test"):
        rows = split[part]
        query = np.c_[(z[rows] - mean) / std, np.ones(len(rows))]
        score = query @ coefficients
        result[part] = classification_metrics(labels[part][rows], score, classes)
        result[part + "_prior_baseline"] = classification_metrics(labels[part][rows], np.tile(prior, (len(rows), 1)), classes)
    return result
