"""
Multi-token degradation: decode the N_MASKS POI slots and measure what parallel decoding costs.

Why this exists
---------------
Stage 5 trains with N_MASKS=10 slots and, at inference, reads every slot from ONE forward pass in
which all ten are still masked. Each slot's argmax is then a marginal, not a draw from the joint:
the decoder implicitly assumes p(x_1..x_M | prompt) = prod_i p(x_i | prompt) (ME-DLM, arXiv
2605.09603, Eq. 6). The symptoms in a POI list are duplicate POIs, adjacent repeats, and slots
that do not "know" what the other slots chose. Until now only slot 0 was ever scored (Acc@k/MRR
over the full catalogue), so none of this was visible.

What is measured (no training, any checkpoint trained with the multi-mask objective)
-----------------------------------------------------------------------------------
For the same examples, these decoders each produce an M-slot list:

  slot0_topM      top-M of slot 0's logits -- the list the current ranking metric implies.
                  Not a joint decode; it is the reference the joint decoders must beat.
  parallel_raw    one pass, argmax per slot, no constraint -- what the model literally emits.
  parallel_dedup  one pass, slots committed in confidence order, no POI placed twice.
  slot_order      one pass, slots filled 0..M-1, no POI placed twice -- the edit refinement's draft.
  iter_T{T}       LLaDA-style low-confidence remasking in T steps (M/T slots committed per
                  step, committed slots written back as real <poi_i> tokens so later steps
                  condition on them). T = M is fully sequential, T = 1 is parallel_dedup.

and per decoder: duplicate rate, distinct POIs per list, adjacent repeats, distinct categories,
Hit@{1,5,10} and MRR@M of the list.

Caveat that must travel with the numbers: training only ever shows the model all-masked slots,
so iter_T>1 asks it to read partly filled slots it has never seen. A gap between parallel and
iterative therefore mixes "parallel decoding degrades" with "partial states are off-distribution".
That is why the fix is draft (one parallel pass, in-distribution) + edit passes TRAINED on the
model's own drafts, as ME-DLM does, rather than more unmasking steps.

The fix: ME-DLM edit refinement, replacement-only
-------------------------------------------------
ME-DLM (arXiv 2605.09603) drafts with mask diffusion, then runs edit steps in which the SAME model
reads the full draft (no masks left) and predicts, per position, a replace / delete / insert. Our
output is a fixed-length list of M POIs, so only replacement is kept: the paper never tests that
variant, which the write-up must say. Concretely:

  draft      slot_order_dedup on the all-masked pass (the pass the model was trained on): slot 0
             takes its best POI, slot 1 its best among the rest, ... -- slot index is rank, so the
             draft's Acc@1 is exactly today's slot-0 Acc@1.
  edit step  write the M POIs back into the slots as <poi_i> tokens, one forward pass, decode
             the slot logits again with slot_order_dedup. A slot whose prediction equals what is
             already there is "keep"; anything else is a replacement. Stop when no row changes
             (ME-DLM's empty edit) or after n_edit steps (ME-DLM: 1/4 of the budget, cap 32;
             M = 10 needs at most 3).
  training   edit_targets(draft, target) = the true POI first, then the draft without it, cut
             to M -- the fixed-length form of ME-DLM's minimal script (one insertion at the
             front + one deletion at the end). The draft is the model's own, taken from the
             training forward pass that already ran (ME-DLM: self-generated drafts beat rule-based
             noise, 60.0 vs 55.0), so it costs one extra forward on the batches that get it.

list_ranks() turns a decoded list into a rank over the whole catalogue (or the 501 candidates of
the LLMGPR protocol): a target in the list ranks at its slot, otherwise at M + its rank among the
POIs not in the list, scored by the last pass's slot-0 logits. Acc@k / MRR / HR@k / NDCG@k keep
their definitions, so E = 0 (the draft) and E = 1..3 are directly comparable.
"""

from __future__ import annotations

import math

import torch

NEG_INF = float("-inf")


# --------------------------------------------------------------------------
# step schedule
# --------------------------------------------------------------------------

def transfer_schedule(n_slots: int, n_steps: int) -> list[int]:
    """Slots to commit per step, LLaDA's get_num_transfer_tokens rule: equal split, the
    remainder going to the earliest steps. Sums to n_slots exactly."""
    n_steps = max(1, min(n_steps, n_slots))
    base, rem = divmod(n_slots, n_steps)
    return [base + (1 if s < rem else 0) for s in range(n_steps)]


# --------------------------------------------------------------------------
# one-pass decoders
# --------------------------------------------------------------------------

@torch.no_grad()
def parallel_raw(logits: torch.Tensor) -> torch.Tensor:
    """[B, M, N] -> [B, M]: argmax per slot, independently. Duplicates allowed."""
    return logits.argmax(-1)


@torch.no_grad()
def slot0_topm(logits: torch.Tensor) -> torch.Tensor:
    """[B, M, N] -> [B, M]: the M best POIs of slot 0 (distinct by construction)."""
    M = logits.shape[1]
    return logits[:, 0, :].topk(M, dim=-1).indices


@torch.no_grad()
def commit_by_confidence(logits, out, filled, placed, k, dedup=True):
    """Commit k more slots per row, most confident first, in place.

    logits [B, M, N] (raw scores), out [B, M] long (-1 = still masked), filled [B, M] bool,
    placed [B, N] bool (POIs already in the list). Slots are committed one at a time so that,
    with dedup, two slots in the same step can never take the same POI: after each commit the
    POI is removed from every remaining slot's choice. Returns the [B] count actually committed.
    """
    B, M, N = logits.shape
    rows = torch.arange(B, device=logits.device)
    committed = torch.zeros(B, dtype=torch.long, device=logits.device)
    for _ in range(k):
        lg = logits.masked_fill(placed.unsqueeze(1), NEG_INF) if dedup else logits
        # confidence = softmax max-prob of each still-masked slot over the allowed POIs
        conf, arg = lg.float().softmax(-1).max(-1)                    # [B, M]
        conf = conf.masked_fill(filled, NEG_INF)
        best_conf, slot = conf.max(-1)                                 # [B]
        live = torch.isfinite(best_conf)                               # row still has a masked slot
        if not bool(live.any()):
            break
        poi = arg[rows, slot]
        r = rows[live]
        out[r, slot[live]] = poi[live]
        filled[r, slot[live]] = True
        placed[r, poi[live]] = True
        committed += live.long()
    return committed


@torch.no_grad()
def slot_order_dedup(logits: torch.Tensor) -> torch.Tensor:
    """[B, M, N] -> [B, M]: one pass, slot 0 first, each slot taking its best POI not already
    placed. Slot index = rank, so this is the draft for a RANKED list: slot 0 is exactly slot 0's
    argmax (draft Acc@1 == the paper's slot-0 Acc@1), and it is the order oracle_select trains
    the slots in. parallel_dedup's confidence order can instead let a later, more confident slot
    take slot 0's POI and push the right answer down the list."""
    B, M, N = logits.shape
    rows = torch.arange(B, device=logits.device)
    out = torch.empty(B, M, dtype=torch.long, device=logits.device)
    placed = torch.zeros(B, N, dtype=torch.bool, device=logits.device)
    for t in range(M):
        p = logits[:, t, :].masked_fill(placed, NEG_INF).argmax(-1)
        out[:, t] = p
        placed[rows, p] = True
    return out


@torch.no_grad()
def parallel_dedup(logits: torch.Tensor) -> torch.Tensor:
    """[B, M, N] -> [B, M]: one pass, every slot committed in confidence order, no repeats."""
    B, M, N = logits.shape
    out = torch.full((B, M), -1, dtype=torch.long, device=logits.device)
    filled = torch.zeros(B, M, dtype=torch.bool, device=logits.device)
    placed = torch.zeros(B, N, dtype=torch.bool, device=logits.device)
    commit_by_confidence(logits, out, filled, placed, M, dedup=True)
    return out


# --------------------------------------------------------------------------
# iterative (low-confidence remasking) decoder
# --------------------------------------------------------------------------

@torch.no_grad()
def iterative_decode(slot_logits_fn, input_ids, mask_pos, n_steps, poi_id_start,
                     dedup=True, first_logits=None):
    """LLaDA low-confidence remasking over the M slots.

    slot_logits_fn(ids [B, L], mask_pos [B, M]) -> [B, M, N] restricted POI logits.
    Committed slots are written back into ids as real POI tokens (poi_id_start + poi), so the
    frozen W_POI substitution in the model's embedding wrapper feeds them in exactly like POIs in
    the prompt. first_logits, if given, is reused for step 0 (saves the pass the parallel
    decoders already paid for). Returns (lists [B, M], number of forward passes run).
    """
    ids = input_ids.clone()
    B, M = mask_pos.shape
    rows = torch.arange(B, device=ids.device).unsqueeze(1).expand(B, M)
    out = filled = placed = None
    passes = 0
    for s, k in enumerate(transfer_schedule(M, n_steps)):
        if s == 0 and first_logits is not None:
            logits = first_logits
        else:
            logits = slot_logits_fn(ids, mask_pos)
            passes += 1
        if out is None:
            N = logits.shape[-1]
            out = torch.full((B, M), -1, dtype=torch.long, device=logits.device)
            filled = torch.zeros(B, M, dtype=torch.bool, device=logits.device)
            placed = torch.zeros(B, N, dtype=torch.bool, device=logits.device)
        commit_by_confidence(logits, out, filled, placed, k, dedup=dedup)
        # write the committed slots back as POI tokens for the next step
        tok = torch.where(filled, out + poi_id_start, ids[rows, mask_pos].to(out.device))
        ids[rows, mask_pos] = tok.to(ids.device)
    return out, passes


# --------------------------------------------------------------------------
# ME-DLM edit refinement (replacement-only, fixed length)
# --------------------------------------------------------------------------

def restrict(logits: torch.Tensor, allowed: torch.Tensor | None) -> torch.Tensor:
    """Mask POIs outside `allowed` ([B, N] bool) to -inf; logits [B, N] or [B, M, N]."""
    if allowed is None:
        return logits
    a = allowed.to(logits.device)
    return logits.masked_fill(~(a.unsqueeze(1) if logits.dim() == 3 else a), NEG_INF)


def write_slots(input_ids: torch.Tensor, mask_pos: torch.Tensor, lists: torch.Tensor,
                poi_id_start: int) -> torch.Tensor:
    """Copy of input_ids with the M slots holding the list's POIs as <poi_i> token ids."""
    ids = input_ids.clone()
    ids.scatter_(1, mask_pos.to(ids.device), (lists.to(ids.device) + poi_id_start).to(ids.dtype))
    return ids


@torch.no_grad()
def edit_targets(draft: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """[B, M] draft, [B] true POI -> [B, M] edit target: the true POI first, then the draft
    without it in its own order, cut to M. A draft already starting with the target is unchanged."""
    B, M = draft.shape
    keep = draft != target.view(B, 1)
    order = torch.sort((~keep).to(torch.int8), dim=1, stable=True).indices   # kept entries first
    rest = draft.gather(1, order)[:, :M - 1]
    return torch.cat([target.view(B, 1), rest], dim=1)


@torch.no_grad()
def refine_decode(slot_logits_fn, input_ids, mask_pos, first_logits, n_edit, poi_id_start,
                  allowed=None):
    """Draft (slot_order_dedup on the all-masked pass) + up to n_edit replacement-only edit passes.

    Returns dict with, for e = 0..n_edit (0 = the draft):
      lists[e]   [B, M] decoded list after e edit steps
      slot0[e]   [B, N] slot-0 logits of the pass that produced lists[e] (for list_ranks)
      changed[e] fraction of rows whose list changed at step e (changed[0] = 1.0)
      passes     forward passes actually run (early stop once no row changes)
    """
    lg = restrict(first_logits, allowed)
    cur = slot_order_dedup(lg)
    lists, slot0, changed = [cur], [lg[:, 0, :]], [1.0]
    passes, done = 0, False
    for _ in range(n_edit):
        if done:                       # converged: later steps would reproduce the same list
            lists.append(cur); slot0.append(slot0[-1]); changed.append(0.0)
            continue
        lg = restrict(slot_logits_fn(write_slots(input_ids, mask_pos, cur, poi_id_start), mask_pos),
                      allowed)
        passes += 1
        new = slot_order_dedup(lg)
        row_changed = (new != cur).any(-1)
        lists.append(new); slot0.append(lg[:, 0, :]); changed.append(float(row_changed.float().mean()))
        done = not bool(row_changed.any())
        cur = new
    return dict(lists=lists, slot0=slot0, changed=changed, passes=passes)


@torch.no_grad()
def list_ranks(lists: torch.Tensor, slot0_logits: torch.Tensor, target: torch.Tensor,
               allowed: torch.Tensor | None = None) -> torch.Tensor:
    """Rank (1 = best) of the target given a decoded list: its slot if listed, otherwise
    M + its rank among the unlisted (and allowed) POIs by slot0_logits, strict-greater ties as in
    _val_pass. lists [B, M], slot0_logits [B, N], target [B], allowed [B, N] bool or None."""
    B, M = lists.shape
    N = slot0_logits.shape[1]
    hit = lists == target.view(B, 1)
    in_list = hit.any(-1)
    pos = hit.float().argmax(-1).long() + 1
    listed = torch.zeros(B, N, dtype=torch.bool, device=lists.device).scatter_(1, lists, True)
    s = slot0_logits.float().to(lists.device)
    better = (s > s.gather(1, target.view(B, 1))) & ~listed
    if allowed is not None:
        better &= allowed.to(lists.device)
    return torch.where(in_list, pos, M + better.sum(1) + 1)


def rank_metrics(ranks) -> dict:
    """Acc@1/5/10 + MRR (full catalogue, notebook naming) and HR/NDCG@5/10 (LLMGPR naming)."""
    r = torch.as_tensor(ranks, dtype=torch.float)
    out = {"n": int(r.numel())}
    if r.numel() == 0:
        return out
    for k in (1, 5, 10):
        out[f"acc{k}"] = float((r <= k).float().mean())
    out["mrr"] = float((1.0 / r).mean())
    for k in (5, 10):
        hit = (r <= k).float()
        out[f"HR@{k}"] = float(hit.mean())
        out[f"NDCG@{k}"] = float((hit / torch.log2(r + 1.0)).mean())
    return out


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

@torch.no_grad()
def list_stats(lists: torch.Tensor, target: torch.Tensor, poi_cat_ids: torch.Tensor | None = None,
               ks=(1, 5, 10)) -> dict:
    """Per-row sums (caller divides by n) for one decoder's lists.

    lists [B, M] long (POI ids), target [B] long, poi_cat_ids [N] long (category id per POI).
    """
    B, M = lists.shape
    srt = lists.sort(-1).values
    n_distinct = 1 + (srt[:, 1:] != srt[:, :-1]).sum(-1)              # [B]
    hit_pos = (lists == target.view(B, 1))
    first = torch.where(hit_pos.any(-1), hit_pos.float().argmax(-1), torch.full_like(target, M))
    st = {
        "dup_rows": float((n_distinct < M).sum()),
        "distinct": float(n_distinct.sum()),
        "adjacent_repeats": float((lists[:, 1:] == lists[:, :-1]).sum()),
        "mrr": float(torch.where(first < M, 1.0 / (first.float() + 1.0), torch.zeros_like(first, dtype=torch.float)).sum()),
    }
    for k in ks:
        if k <= M:
            st[f"hit@{k}"] = float(hit_pos[:, :k].any(-1).sum())
    if poi_cat_ids is not None:
        cats = poi_cat_ids.to(lists.device)[lists].sort(-1).values
        st["distinct_cats"] = float((1 + (cats[:, 1:] != cats[:, :-1]).sum(-1)).sum())
    return st


@torch.no_grad()
def slot0_rank_stats(slot0_logits: torch.Tensor, target: torch.Tensor) -> dict:
    """The metric the paper reports today: rank of the target in slot 0 over the full catalogue."""
    r = (slot0_logits > slot0_logits.gather(1, target.view(-1, 1))).sum(1) + 1
    return {"acc@1": float((r <= 1).sum()), "acc@5": float((r <= 5).sum()),
            "acc@10": float((r <= 10).sum()), "mrr_full": float((1.0 / r.float()).sum())}


class DegradationMeter:
    """Accumulates list_stats per decoder over batches; .summary() -> means per decoder."""

    def __init__(self):
        self.n = 0
        self.sums: dict[str, dict[str, float]] = {}
        self.passes: dict[str, int] = {}
        self.agree: dict[str, float] = {}

    def add(self, name, stats, passes=0):
        d = self.sums.setdefault(name, {})
        for k, v in stats.items():
            d[k] = d.get(k, 0.0) + v
        self.passes[name] = self.passes.get(name, 0) + passes

    def add_agreement(self, name, a, b):
        """Mean |a ∩ b| / M between two decoders' lists (set overlap, order ignored)."""
        M = a.shape[1]
        inter = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).sum(-1).float() / M
        self.agree[name] = self.agree.get(name, 0.0) + float(inter.sum())

    def summary(self):
        n = max(self.n, 1)
        out = {name: {k: v / n for k, v in d.items()} for name, d in self.sums.items()}
        for name, p in self.passes.items():
            out[name]["passes_per_example_batch"] = p
        out["_agreement"] = {k: v / n for k, v in self.agree.items()}
        out["_n"] = self.n
        return out


def format_summary(summary: dict, title: str) -> str:
    cols = ["dup_rows", "distinct", "adjacent_repeats", "distinct_cats",
            "hit@1", "hit@5", "hit@10", "mrr"]
    lines = [f"[multitoken] {title}  n={summary['_n']}",
             "  decoder            " + "  ".join(f"{c:>10s}" for c in cols)]
    for name, d in summary.items():
        if name.startswith("_") or name == "slot0_rank":
            continue
        lines.append(f"  {name:<18s} " + "  ".join(
            f"{d[c]:10.4f}" if c in d else f"{'-':>10s}" for c in cols))
    if "slot0_rank" in summary:
        d = summary["slot0_rank"]
        lines.append("  reference (paper metric, slot-0 full-catalogue rank): "
                     + "  ".join(f"{k}={d[k]:.4f}" for k in ("acc@1", "acc@5", "acc@10", "mrr_full")))
    for k, v in summary.get("_agreement", {}).items():
        lines.append(f"  overlap {k}: {v:.4f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# self-check
# --------------------------------------------------------------------------

def _self_check():
    print("SELF-CHECK  multitoken_decode.py")
    ok = lambda n, c: (print(f"  {'PASS' if c else 'FAIL'}  {n}"), c)[1]
    res = []
    torch.manual_seed(0)
    B, M, N = 5, 10, 30

    res.append(ok("schedule sums to M for every T", all(sum(transfer_schedule(M, T)) == M
                                                       for T in range(1, 12))))
    res.append(ok("schedule T=3 is [4,3,3]", transfer_schedule(10, 3) == [4, 3, 3]))

    # A model whose every slot prefers POI 7: raw duplicates, dedup must not.
    logits = torch.randn(B, M, N) * 0.1
    logits[:, :, 7] = 5.0
    raw = parallel_raw(logits)
    res.append(ok("parallel_raw reproduces the collapse (all slots = 7)", bool((raw == 7).all())))
    st = list_stats(raw, torch.full((B,), 7))
    res.append(ok("...counted as a duplicate row with 1 distinct POI",
                  st["dup_rows"] == B and st["distinct"] == B and st["adjacent_repeats"] == B * (M - 1)))
    dd = parallel_dedup(logits)
    res.append(ok("parallel_dedup gives M distinct POIs per row",
                  all(len(set(r.tolist())) == M for r in dd)))
    res.append(ok("...and the most confident slot still gets POI 7",
                  bool(((dd == 7).sum(-1) == 1).all())))
    res.append(ok("no slot left unfilled", bool((dd >= 0).all())))

    # slot order vs confidence order: slot 3 is MORE confident about slot 0's argmax
    lg_so = torch.zeros(1, M, N)
    lg_so[0, 0, 4] = 2.0
    lg_so[0, 3, 4] = 9.0
    so, co = slot_order_dedup(lg_so), parallel_dedup(lg_so)
    res.append(ok("slot_order_dedup keeps slot 0's argmax at slot 0", int(so[0, 0]) == 4))
    res.append(ok("...where confidence order moves it to slot 3", int(co[0, 3]) == 4 and int(co[0, 0]) != 4))
    rr = torch.randn(B, M, N)
    res.append(ok("slot_order_dedup: distinct, slot 0 == slot-0 argmax",
                  all(len(set(r.tolist())) == M for r in slot_order_dedup(rr))
                  and torch.equal(slot_order_dedup(rr)[:, 0], rr[:, 0].argmax(-1))))

    # slot0_topM is distinct and ordered
    t0 = slot0_topm(torch.randn(B, M, N))
    res.append(ok("slot0_topM distinct", all(len(set(r.tolist())) == M for r in t0)))

    # Hit/MRR
    lists = torch.arange(M).repeat(B, 1)
    tgt = torch.tensor([0, 4, 9, 20, 5])
    st = list_stats(lists, tgt)
    res.append(ok("hit@1 / hit@5 / hit@10 counts", (st["hit@1"], st["hit@5"], st["hit@10"]) == (1, 2, 4)))
    exp_mrr = 1 / 1 + 1 / 5 + 1 / 10 + 0 + 1 / 6
    res.append(ok("MRR@M", abs(st["mrr"] - exp_mrr) < 1e-6))
    cats = torch.arange(N) % 3
    st = list_stats(lists, tgt, cats)
    res.append(ok("distinct categories", st["distinct_cats"] == 3 * B))

    # Iterative decoder: a fake model in which a committed POI p makes p+1 the best choice for
    # every still-masked slot -- the decoder must see what it wrote back.
    POI0 = 1000
    MASK = 999

    def fake_fn(ids, mask_pos):
        Bq, Mq = mask_pos.shape
        rows = torch.arange(Bq).unsqueeze(1).expand(Bq, Mq)
        slot_tok = ids[rows, mask_pos]
        lg = torch.zeros(Bq, Mq, N)
        lg[:, :, 0] = 3.0
        for b in range(Bq):
            done = [int(t) - POI0 for t in slot_tok[b] if t != MASK]
            if done:
                lg[b, :, (max(done) + 1) % N] = 6.0
        # slot confidence decreasing with slot index so commit order is deterministic
        lg += torch.linspace(0.5, 0, Mq).view(1, Mq, 1) * (lg == lg.max(-1, keepdim=True).values)
        return lg

    L = 6 + M
    ids = torch.zeros(B, L, dtype=torch.long)
    ids[:, 6:] = MASK
    mpos = torch.arange(6, L).repeat(B, 1)
    seq, passes = iterative_decode(fake_fn, ids, mpos, n_steps=M, poi_id_start=POI0)
    res.append(ok("iterative T=M ran M forward passes", passes == M))
    res.append(ok("iterative T=M conditions on what it wrote (0,1,2,...,9)",
                  all(r.tolist() == list(range(M)) for r in seq)))
    par, p1 = iterative_decode(fake_fn, ids, mpos, n_steps=1, poi_id_start=POI0)
    res.append(ok("iterative T=1 is one pass and equals parallel_dedup",
                  p1 == 1 and torch.equal(par, parallel_dedup(fake_fn(ids, mpos)))))
    res.append(ok("input ids not modified in place", bool((ids[:, 6:] == MASK).all())))
    first = fake_fn(ids, mpos)
    seq2, passes2 = iterative_decode(fake_fn, ids, mpos, n_steps=M, poi_id_start=POI0,
                                     first_logits=first)
    res.append(ok("first_logits reuse saves one pass and changes nothing",
                  passes2 == M - 1 and torch.equal(seq, seq2)))

    # slot-0 rank reference
    lg0 = torch.tensor([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]])
    st0 = slot0_rank_stats(lg0, torch.tensor([0, 0]))
    res.append(ok("slot-0 rank reference", st0["acc@1"] == 1 and abs(st0["mrr_full"] - (1 + 1 / 3)) < 1e-6))

    # meter
    mt = DegradationMeter()
    mt.n = B
    mt.add("x", {"hit@1": 2.0}, passes=1)
    a = torch.arange(M).repeat(B, 1)
    mt.add_agreement("a~a", a, a)
    sm = mt.summary()
    res.append(ok("meter averages and agreement", abs(sm["x"]["hit@1"] - 2 / B) < 1e-9
                  and abs(sm["_agreement"]["a~a"] - 1.0) < 1e-9))

    # --- edit targets ---
    d = torch.tensor([[5, 6, 7, 8], [3, 9, 4, 1], [2, 0, 1, 3]])
    y = edit_targets(d, torch.tensor([7, 3, 11]))
    res.append(ok("edit target: true POI moved to the front, order kept",
                  y[0].tolist() == [7, 5, 6, 8]))
    res.append(ok("edit target: draft already right is unchanged", y[1].tolist() == [3, 9, 4, 1]))
    res.append(ok("edit target: absent POI inserted, last draft entry dropped",
                  y[2].tolist() == [11, 2, 0, 1]))
    res.append(ok("edit targets have no duplicates",
                  all(len(set(r.tolist())) == 4 for r in y)))

    # --- write_slots ---
    ids = torch.zeros(2, 8, dtype=torch.long)
    mp = torch.tensor([[4, 5, 6, 7], [4, 5, 6, 7]])
    w = write_slots(ids, mp, torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]), POI0)
    res.append(ok("write_slots puts poi_id_start + POI at the slots only",
                  w[0, 4:].tolist() == [1001, 1002, 1003, 1004] and bool((w[:, :4] == 0).all())
                  and bool((ids == 0).all())))

    # --- list_ranks ---
    lists = torch.tensor([[3, 1, 2], [3, 1, 2]])
    s0 = torch.tensor([[0.0, 5.0, 4.0, 3.0, 9.0, 1.0, 8.0],
                       [0.0, 5.0, 4.0, 3.0, 9.0, 1.0, 8.0]])
    rk = list_ranks(lists, s0, torch.tensor([2, 5]))
    # row 0: listed at slot 3. row 1: unlisted POIs better than POI 5 (score 1) are 4 (9) and 6 (8)
    res.append(ok("list_ranks: listed -> slot, unlisted -> M + rank among unlisted",
                  rk.tolist() == [3, 3 + 2 + 1]))
    allowed = torch.ones(2, 7, dtype=torch.bool)
    allowed[:, 4] = False
    rk2 = list_ranks(lists, s0, torch.tensor([2, 5]), allowed)
    res.append(ok("list_ranks: a disallowed POI does not count against the target",
                  rk2.tolist() == [3, 3 + 1 + 1]))
    # Consistency with the paper metric: a list equal to slot 0's top-M gives the SAME rank as
    # ranking slot 0 directly, for every target.
    lg = torch.randn(B, M, N)
    top = slot0_topm(lg)
    tg = torch.randint(0, N, (B,))
    r_list = list_ranks(top, lg[:, 0, :], tg)
    r_direct = (lg[:, 0, :] > lg[:, 0, :].gather(1, tg.view(-1, 1))).sum(1) + 1
    res.append(ok("list_ranks on slot0_topM == the slot-0 rank (_val_pass)", torch.equal(r_list, r_direct)))
    rm = rank_metrics([1, 2, 11])
    res.append(ok("rank_metrics", abs(rm["acc1"] - 1 / 3) < 1e-6 and abs(rm["HR@10"] - 2 / 3) < 1e-6
                  and abs(rm["NDCG@5"] - (1 + 1 / math.log2(3)) / 3) < 1e-6))

    # --- refine_decode: a fake model whose edit pass, seeing a draft, prefers POI 0 at slot 0 ---
    def edit_fn(ids_, mpos_):
        Bq, Mq = mpos_.shape
        rows_ = torch.arange(Bq).unsqueeze(1).expand(Bq, Mq)
        lg_ = torch.randn(Bq, Mq, N, generator=torch.Generator().manual_seed(1)) * 0.01
        filled_ = (ids_[rows_, mpos_] != MASK).all(-1)                 # edit mode: no masks left
        lg_[:, torch.arange(Mq), torch.arange(Mq) + 1] = 2.0           # draft: slot i -> POI i+1
        lg_[filled_, 0, 0] = 9.0                                       # edit: slot 0 -> POI 0
        return lg_

    ids3 = torch.zeros(B, 6 + M, dtype=torch.long)
    ids3[:, 6:] = MASK
    mp3 = torch.arange(6, 6 + M).repeat(B, 1)
    rd = refine_decode(edit_fn, ids3, mp3, edit_fn(ids3, mp3), n_edit=3, poi_id_start=POI0)
    res.append(ok("refine: draft is slot i -> POI i+1", rd["lists"][0][0].tolist() == list(range(1, M + 1))))
    res.append(ok("refine: first edit replaces slot 0 with POI 0",
                  int(rd["lists"][1][0, 0]) == 0 and rd["changed"][1] == 1.0))
    res.append(ok("refine: stops once nothing changes (2 passes, not 3)",
                  rd["passes"] == 2 and rd["changed"][2] == 0.0 and len(rd["lists"]) == 4
                  and torch.equal(rd["lists"][3], rd["lists"][1])))
    res.append(ok("refine: lists stay duplicate-free", all(len(set(r.tolist())) == M
                                                           for L_ in rd["lists"] for r in L_)))
    al = torch.ones(B, N, dtype=torch.bool)
    al[:, 0] = False
    rd2 = refine_decode(edit_fn, ids3, mp3, edit_fn(ids3, mp3), n_edit=3, poi_id_start=POI0, allowed=al)
    res.append(ok("refine: never emits a POI outside the candidate set",
                  all(not bool((L_ == 0).any()) for L_ in rd2["lists"])))
    return all(res)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_check() else 1)
