"""Relation-aware Euclidean user encoders (symmetric undirected adaptations).

MuRE: diagonal relation scaling + translation + entity biases (Balazevic 2019).
DistMult: diagonal bilinear scoring. RESCAL: full relation-matrix scoring.
MuRE/RESCAL scores average both directions because our user relations are undirected.
"""
import copy
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class RelationalUserModel(nn.Module):
    def __init__(self, name, n_users, n_relations, dim):
        super().__init__()
        self.name = name
        self.ent = nn.Embedding(n_users, dim)
        nn.init.normal_(self.ent.weight, std=.1)
        if name == "mure":
            self.scale = nn.Embedding(n_relations, dim)
            self.translation = nn.Embedding(n_relations, dim)
            self.bias = nn.Embedding(n_users, 1)
            nn.init.ones_(self.scale.weight)
            nn.init.zeros_(self.translation.weight)
            nn.init.zeros_(self.bias.weight)
        elif name == "distmult":
            self.relation = nn.Embedding(n_relations, dim)
            nn.init.ones_(self.relation.weight)
        elif name == "rescal":
            self.matrix = nn.Parameter(torch.eye(dim).repeat(n_relations, 1, 1))
        else:
            raise ValueError(name)

    def score(self, h, r, t):
        # h/r/t may have query and candidate axes; torch broadcasting is explicit.
        eh, et = self.ent(h), self.ent(t)
        if self.name == "mure":
            scale, shift = self.scale(r), self.translation(r)
            forward = -((scale * eh - et - shift) ** 2).sum(-1)
            reverse = -((scale * et - eh - shift) ** 2).sum(-1)
            return (forward + reverse) / 2 + self.bias(h).squeeze(-1) + self.bias(t).squeeze(-1)
        if self.name == "distmult":
            return (eh * self.relation(r) * et).sum(-1)
        matrix = self.matrix[r]
        symmetric = (matrix + matrix.transpose(-1, -2)) / 2
        transformed = torch.matmul(eh.unsqueeze(-2), symmetric).squeeze(-2)
        return (transformed * et).sum(-1)


def training_triples(edges, train_pairs, user_ids):
    index = {int(u): i for i, u in enumerate(user_ids)}
    relations = {name: i for i, name in enumerate(sorted(edges.relation.unique()))}
    allowed = set(map(tuple, train_pairs.tolist()))
    train = edges[[tuple(pair) in allowed for pair in edges[["u1", "u2"]].to_numpy()]].copy()
    co = train.relation == "CO_PRESENT"
    median = float(train.loc[co, "weight"].median()) if co.any() else 1.
    triples, weights = [], []
    for row in train.itertuples():
        u, v, r = index[int(row.u1)], index[int(row.u2)], relations[row.relation]
        weight = float(row.weight) / median if row.relation == "CO_PRESENT" else 1.
        triples.extend([(u, r, v), (v, r, u)])
        weights.extend([weight, weight])
    return np.asarray(triples, dtype=np.int64), np.asarray(weights), relations


@torch.no_grad()
def native_metrics(model, edges, positive_pairs, queries, user_ids, relations, active):
    from user_graph_bench import score_metrics
    pair_relations = {}
    for row in edges.itertuples():
        pair_relations.setdefault((row.u1, row.u2), []).append(row.relation)
    source, candidates = queries
    device = next(model.parameters()).device
    scores, names = [], []
    for i, (u, targets) in enumerate(zip(source, candidates)):
        pair = tuple(sorted((int(user_ids[u]), int(user_ids[targets[0]]))))
        for relation in pair_relations[pair]:
            h = torch.full((len(targets),), int(u), device=device)
            r = torch.full_like(h, relations[relation])
            t = torch.as_tensor(targets, device=device)
            value = model.score(h, r, t).cpu().numpy()
            # No learned social representation for an isolated endpoint.
            value[(~active[targets]) | (not active[u])] = 0.
            scores.append(value); names.append(relation)
    scores = np.asarray(scores)
    return dict(overall=score_metrics(scores),
                per_relation={name: score_metrics(scores[np.asarray(names) == name]) for name in sorted(set(names))})


def train_relational(name, graph, edges, train_pairs, user_ids, val_queries, seed, args):
    from user_graph_bench import evaluate
    started = time.time()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    triples, weights, relations = training_triples(edges, train_pairs, user_ids)
    model = RelationalUserModel(name, len(graph), len(relations), args.dim).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    triples = torch.from_numpy(triples)
    weights = torch.as_tensor(weights, dtype=torch.float32)
    degree = np.asarray([sum(nb.values()) for nb in graph])
    noise = torch.as_tensor(degree ** .75 / (degree ** .75).sum(), dtype=torch.float32)
    active = degree > 0
    history, best, best_epoch, best_state = [], -1., 0, None
    for epoch in range(1, args.epochs + 1):
        order = torch.multinomial(weights, args.pairs_per_epoch, replacement=True, generator=generator)
        total = 0.
        for start in range(0, len(order), args.batch_size):
            batch = triples[order[start:start + args.batch_size]].to(args.device)
            negative = torch.multinomial(noise, len(batch) * args.negatives, replacement=True,
                                        generator=generator).reshape(len(batch), args.negatives).to(args.device)
            h, r, t = batch.unbind(1)
            positive_score = model.score(h, r, t)
            negative_score = model.score(h[:, None], r[:, None], negative)
            loss = -F.logsigmoid(positive_score).mean() - F.logsigmoid(-negative_score).sum(1).mean()
            # Same fixed regularization for relational encoders; report separately from walk settings.
            loss = loss + args.relational_l2 * model.ent.weight.square().mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += float(loss.detach()) * len(batch)
        z = model.ent.weight.detach().cpu().numpy().copy(); z[~active] = 0.
        row = dict(epoch=epoch, loss=total / len(order))
        if val_queries is None:
            # Full audited-graph refit: epoch count is selected beforehand on validation.
            best_epoch, best_state = epoch, copy.deepcopy(model.state_dict())
        else:
            val = evaluate(z, val_queries)
            row.update(val_ap=val["ap"], val_auc=val["auc"])
            if val["ap"] > best:
                best, best_epoch, best_state = val["ap"], epoch, copy.deepcopy(model.state_dict())
        history.append(row)
        print(f"{name} seed={seed} " + " ".join(f"{k}={v:.4f}" for k, v in row.items()), flush=True)
    model.load_state_dict(best_state); model.eval()
    z = model.ent.weight.detach().cpu().numpy().copy(); z[~active] = 0.
    return z, dict(best_epoch=best_epoch, history=history, train_seconds=time.time() - started,
                   n_parameters=sum(p.numel() for p in model.parameters())), model, relations
