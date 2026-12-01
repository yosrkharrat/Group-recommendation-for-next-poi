# Euclidean user-graph embedding comparison

This experiment learns separate user vectors from the audited user-user graph.
It is independent of the hyperbolic POI-KG comparison. MuRE is now refitted on the
full safe training graph and supplies the separate stage-5 user-token branch;
POI embeddings and their alignment remain unchanged.

## Models

| CLI name | Method | Training signal |
| --- | --- | --- |
| `deepwalk` | Weighted DeepWalk-style walks + skip-gram negative sampling | First-order random-walk contexts |
| `node2vec` | Weighted second-order walks + skip-gram negative sampling | Return/in-out-biased walk contexts (`p=1`, `q=0.5` by default) |
| `line1` | LINE first-order negative-sampling objective | Weighted adjacent-user pairs |
| `mure` | MuRE: diagonal scaling, translation, entity biases | Relation-labelled friendship/co-presence triples |
| `distmult` | DistMult diagonal bilinear encoder | Relation-labelled friendship/co-presence triples |
| `rescal` | RESCAL full relation-matrix encoder | Relation-labelled friendship/co-presence triples |

These are local implementations. The DeepWalk variant uses negative sampling
and weighted transitions, rather than the original hierarchical softmax.
With `p=q=1`, node2vec has the same walk distribution as this DeepWalk variant.
All export a 64-dimensional input-user table by default. The walk methods also
train a context table; LINE-1st shares one table. Parameter counts are recorded:
equal vector dimensions should not be described as equal parameter counts.
MuRE and RESCAL use the mean of both directional scores to respect undirected
user relations; these adaptations are explicitly symmetric. DistMult is already
symmetric. The three relational encoders preserve relation labels during training
and export their entity table as the user vectors. They use Adam and a fixed L2
penalty; walk encoders use SparseAdam. Native relation scores and parameters are
saved separately, including per-relation validation/test diagnostics.

Sources: [DeepWalk](https://arxiv.org/abs/1403.6652),
[node2vec](https://arxiv.org/abs/1607.00653),
[LINE](https://arxiv.org/abs/1503.03578).
Relational model sources: [MuRE/MuRP](https://arxiv.org/abs/1905.09791),
[DistMult](https://arxiv.org/abs/1412.6575),
[RESCAL](https://icml.cc/2011/papers/438_icmlpaper.pdf).

## Shared graph and protocol

- Verify the social CSV fingerprint and manifest audits for training-only
  check-ins, old friendships and excluded held-out group outings.
- Select `--relations friends|copresence|both` (default `both`). This is a
  **homogeneous weighted projection for walk models**. Relational encoders retain
  both edge labels as separate relation IDs, with the same training normalization.
  Friendship weight is 1; co-presence is normalized by its median weight fitted
  on the training partition; overlapping relation weights are summed.
- Split unique unordered pairs 80/10/10, with `--split-seed 42`. All relations
  and both orientations of a pair stay together. Walks, noise distributions,
  weight normalization and LINE samples use training edges only.
- Hold the split and candidates fixed across models/seeds. Evaluate both query
  directions for each held-out link against 50 sampled unobserved non-neighbours
  (51 candidates including the target). Exclude every observed graph pair from
  evaluation negatives; sample without replacement within a query. Unobserved
  pairs are not confirmed social negatives.
- Use training seeds **42, 43, 44** for initialization, walks, pair sampling and
  negative sampling. Models get the same number of sampled positive pairs per
  epoch and training negatives per pair. Training negatives follow training
  weighted degree to the power 0.75, with replacement; they are not filtered
  using held-out edges.
- Rank with cosine similarity of exported vectors. Choose each run's epoch by
  validation average precision (AP), then the model by mean validation AP across
  seeds. Test metrics do not enter selection. This is a fixed-hyperparameter
  comparison, not a completed hyperparameter search.

All encoder selection uses the common cosine decoder on exported user vectors.
Native relational scores measure the full encoder-plus-decoder system and must
not be silently substituted for the common-cosine scores when comparing vector
quality. A relation-specific positive uses the same negative candidates as its
underlying pair. Pairs with both labels contribute to both native relation reports.

The graph's pre-existing IDF/count weighting was selected using check-in
validation data by `build_social_graph.py`; this benchmark inherits that graph.
The random edge split is a **structural reconstruction diagnostic**, not an
independent temporal next-POI test or future-friendship forecasting test.

## Metrics and coverage

- Validation/test ROC-AUC and AP, with tied scores handled as groups.
- Sampled-candidate test MRR and Hits@1/5/10, using average tie ranks.
- Means and sample std (`ddof=1`) across seeds.
- A common-neighbour baseline on identical candidates, from training adjacency.
- Positive-query coverage when both endpoints retain training neighbours,
  isolated-user counts, and warm-endpoint-only scores in each run's JSON.
  Isolated users receive zero vectors rather than random learned coordinates.

AP depends on the candidate ratio; positive-class prevalence is recorded (1/51
by default). MRR/Hits here rank **users**, not POIs: do not mix these scores with
next-POI results.

## Measuring representation richness (v2)

There is no combined "richness score". Inspect complementary evidence:

| Aspect | Reported metrics | Interpretation |
| --- | --- | --- |
| Link information | Shared-cosine AP/AUC and MRR/Hits; native per-relation scores | Ability to recover social structure |
| Local structure | Training-neighbour recall@10 | Fraction of direct training neighbours recovered in the ten closest active user vectors |
| Dimensional collapse | Effective covariance rank and rank/dimension; constant-dimension fraction; total variance | Whether information is concentrated in a narrow subspace |
| Preference information | Shared ridge-probe accuracy, fixed-vocabulary macro-F1, balanced accuracy and category MRR | How easily held-out future category preferences can be recovered |
| Controls | Random vectors at matching dimension/seeds and training-class-prior probe | Whether apparent richness exceeds uninformative features or category imbalance |

Effective rank is `exp(-sum(p*log(p)))`, with `p` the normalized eigenvalues of
the **centered covariance** (computed from squared singular values). A constant
representation has rank zero. Random vectors can have almost maximal effective
rank without encoding useful preferences. This is a declared covariance-spectrum
diagnostic, not an implementation of the singular-value-based RankMe metric.

The preference probe uses metadata top-level categories and check-ins with the
same per-group exclusion policy as the social graph. Active graph users with
training histories are randomly partitioned 70/15/15 using the fixed split seed.
The ridge classifier is fit to dominant **training-history categories of fit
users**. Validation targets are dominant validation-history categories of the
disjoint validation users; test targets are dominant test-history categories of
the disjoint test users. Users without labels for the relevant future period
are excluded from that probe period, identically for every encoder.

Embedding standardization and supervised coefficients use fit users only. All
models use fixed ridge alpha 1 and the same metadata category vocabulary; macro-F1
averages over that entire vocabulary, while balanced accuracy averages recall
over classes supported by the evaluation targets. Alphabetical order breaks ties
in dominant category and predicted category. The graph encoder is transductive,
so probe-held-out users can exist in the graph, but future preference labels never
train the graph embeddings or the probe. Probe inputs, labels, user partitions,
counts and removed-check-in counts are saved for inspection.

The default probe currently inherits 19 observed top-level metadata strings,
including some unusual/encoding-damaged category roots. This vocabulary is held
fixed across models; category cleanup is not part of this comparison. Future
dominant-category prediction is a preference proxy, not next-POI accuracy.
The inherited check-in splits are chronological per user, rather than one global
cutoff; these probes do not establish strictly causal real-time forecasting.

The graph diagnostic winner is selected by validation AP. A separate
`preference_probe_winner` is selected by validation macro-F1; geometric rank never
selects the winner. Disagreement is a finding, not a reason to choose whichever
test metric looks best.

## Run

Install PyTorch for the host and the existing `requirements.txt`. No extra
graph-embedding package is needed. Defaults use CPU and one thread. Use a new
output directory for each comparison; nonempty directories are rejected.

```bash
python -m unittest discover -s tests -p test_user_graph_bench.py -v
python src/user_graph_bench.py --smoke --out-dir outputs/user_graph_euclidean_smoke
python src/user_graph_bench.py --out-dir outputs/user_graph_euclidean_comparison
```

Defaults: all six models, seeds 42–44, 10 epochs, 100,000 positive pairs/epoch,
dimension 64, 5 training negatives, walk length 20, 5 walks/user, window 5.
`--smoke` reduces to 2 epochs and 2,000 pairs/epoch; its scores only check execution.
For the expanded experiment use a new root, for example:

```bash
python src/user_graph_bench.py --out-dir outputs/user_graph_euclidean_v2_full
```

The preference probe defaults to `data/llmgpr`, dataset `LLMGPR`, with the two
matched-group guard sets and the three-city group training set. For other datasets
provide `--probe-data-dir`, `--probe-dataset`, `--probe-guard-sets` and
`--probe-train-sets`. The probe guard policy must match the social graph. Use
`--skip-preference-probe` only for graph-only/synthetic runs.

```bash
python src/user_graph_bench.py --relations friends --out-dir outputs/user_graph_friends
python src/user_graph_bench.py --relations copresence --out-dir outputs/user_graph_copresence
```

Relation-specific runs have different populations/splits: compare models within
each run. Claims about which relation helps recommendation require identical
downstream examples and candidates across arms.

## Outputs

- `protocol.json`: configuration, versions, source/input fingerprints, guard
  policy, weighting normalization and coverage.
- `split_and_candidates.npz`: split pairs in original IDs; query sources and
  candidates in embedding row indices.
- `user_ids.npy`: original user ID for each embedding row. Only graph users are
  included; never assume row index equals user ID. Other stage-5 users need a
  preference-only fallback.
- `<model>_s<seed>/user_embeddings.npy`, `has_train_neighbours.npy`, `results.json`:
  best-validation vectors, availability mask, metrics, history and vector hash.
  Scores/ranks can be reconstructed from saved vectors and candidates.
- `per_seed.csv`, `summary.csv`: per-run scores and mean/`_std` columns.
- `common_neighbours_baseline.json`: validation/test heuristic scores.
- `selection.json`: graph diagnostic winner and explicit downstream status.
- `richness_per_seed.csv`, `richness_summary.csv`: structural, dimensional and
  preference metrics with seed means/std; each run JSON retains full diagnostics.
- `preference_probe_protocol.json`, `preference_probe_labels_and_split.npz`:
  probe inputs, vocabulary, labels and fixed disjoint-user splits.
- `random_controls.json`: geometry, common-cosine link metrics and preference
  probe scores for random vectors at the same dimensions and seeds.
- Relational runs also save `relational_model.pt` and `relation_ids.json` so
  native relation scores are reproducible, independently of the exported vectors.

## Stage-5 integration: two independent token paths

```text
MuRP POIs -> existing hyperbolic alignment -> frozen <poi_i> tokens
MuRE users -> independent trainable linear projection -> <user_i> tokens
                                      both token types -> LLM -> POI ranking
```

No POI-derived user vector is fused into the MuRE branch. User profiles, POI
histories, group history and the POI scoring path remain as before.

`src/refit_user_mure.py` reads the completed non-smoke benchmark selecting MuRE,
uses the median validation-selected epoch (currently 3) and fixed first seed (42),
then refits on all 10,603 audited training pairs. It never reads test metrics or
preference labels. The resulting 5,134 by 64 vector table and original user IDs
are written to `data/social_graph/LLMGPR/mure/`, along with a provenance sidecar.

```bash
python src/refit_user_mure.py --benchmark-dir outputs/user_graph_euclidean_v2_full
```

This output directory is ignored by Git; transfer all three artifact files with
the data, or refit on the target machine. Existing matching artifacts can be
reused; refitting requires an empty `--out-dir`. Benchmark embeddings trained on
only 80% of edges are rejected by the notebook loader.

`src/mure_user_tokens.py` validates vectors/ID hashes, full-graph status, dataset,
social CSV fingerprint and exclusion policy before the LLM is loaded. It maps
original user IDs into the pipeline's token rows and standardizes the frozen
MuRE features. One trainable affine layer maps 64 features to 2,048 LLM dimensions.
Initialization uses the original LLM vocabulary mean/std, not POI-derived vectors.
Users absent from the graph share a trainable fallback vector. The branch has
135,168 trainable parameters, including the fallback; no extra MLP or user-specific
trainable embedding table is added.

For LLMGPR, `STAGE6B_USER_TOKENS` now defaults to `1`; set it to `0` for the
no-user-token ablation. `STAGE6B_USER_EMBEDDINGS` optionally names the MuRE artifact
(use an absolute path for notebook execution). The old social-smoothing knobs are
removed from the notebook. Historical aggregation remains only in the baseline
and diagnostic module; its unused stage-5 construction wrapper was removed.

The projection/fallback join the existing head optimizer and learn through the
recommendation loss. Checkpoints persist their weights, frozen source buffers and
content-based artifact identity. Both resume paths validate the identity and
restore the projection. Old POI-derived user-token checkpoints are incompatible:
use a new run directory. Refit timing metadata does not change artifact identity.
The validated MuRE source artifact remains required with the dataset for resume
and evaluation, just as the POI artifact does.

CPU tests execute the notebook's actual mixed-token routing, head optimizer
membership and checkpoint functions: text/POI rows remain exact, user projection
gradients update, source MuRE features stay frozen, and restored outputs match
exactly. The real artifact was also checked at 6,889 users and 2,048 output
dimensions (5,134 graph users; 1,755 fallback users).

This establishes integration correctness, not recommendation quality. Full LLM
training still requires verified current POI artifacts, the LLM dependencies and
a suitable GPU. The selected user encoder is not yet a validated downstream winner.

## Historical first comparison (three graph encoders, v1)

The default 10-epoch CPU comparison was executed on the current audited LLMGPR
graph (edge fingerprint `e66a799f71a331a9ca76d42dcbb390cb42a79402b0e0e538781e67c66b154973`).
There are 5,134 graph users and 10,603 unique pairs (10,792 relation rows), split
into 8,483 / 1,060 / 1,060 train/validation/test pairs. Scores below use 50
negative candidates, both query directions, and seeds 42, 43, 44.

| Model | Validation AP, mean ± sample std | Test AP, mean ± sample std | Test MRR, mean ± sample std |
| --- | --- | --- | --- |
| Weighted DeepWalk-SGNS | 0.2407 ± 0.0046 | 0.2092 ± 0.0015 | 0.3519 ± 0.0059 |
| node2vec | 0.2306 ± 0.0052 | 0.2064 ± 0.0022 | 0.3512 ± 0.0008 |
| LINE-1st | 0.2125 ± 0.0125 | 0.1780 ± 0.0043 | 0.3007 ± 0.0042 |

Weighted DeepWalk is the selected **learned graph encoder** under this fixed
configuration. However, the deterministic common-neighbour baseline has higher
validation AP (0.2473; test AP 0.2036). This experiment therefore does not establish
a clear benefit from learned embeddings over a simple graph heuristic.
No significance test or recommendation-performance claim is made.

The training split leaves 420 graph users isolated. Both positive endpoints
retain training neighbours for 82.0% of validation and 80.2% of test queries;
the per-run JSONs include the warm-endpoint-only metrics. Another 1,755 users of
the 6,889-user training dataset have no node in this graph projection at all.

Local results are in `outputs/user_graph_euclidean_comparison/` (ignored by Git).
All nine saved vector hashes and metrics were checked by reloading the vectors
and fixed candidates. Split/candidate exclusions and seed mean/std arithmetic
were verified separately. The test suite passes 20 tests, including same-seed
CPU reproducibility for each model and synthetic end-to-end runs.

## Completed six-model comparison (v2)

The expanded experiment completed **18 runs**: six models with seeds 42, 43, 44,
dimension 64, ten epochs and 100,000 positive training pairs per epoch. Graph,
pair split and candidates match v1. The preference probe fits 3,299 users and
evaluates disjoint validation/test sets of 659/689 users after label filtering.

| Model | Validation link AP, mean ± std | Validation preference macro-F1, mean ± std | Effective covariance rank, mean |
| --- | --- | --- | --- |
| Weighted DeepWalk-SGNS | 0.2407 ± 0.0046 | 0.0493 ± 0.0085 | 49.03 |
| node2vec | 0.2306 ± 0.0052 | **0.0560 ± 0.0037** | 48.78 |
| LINE-1st | 0.2125 ± 0.0125 | 0.0480 ± 0.0061 | 63.31 |
| **MuRE** | **0.3224 ± 0.0033** | 0.0493 ± 0.0034 | 55.97 |
| DistMult | 0.2488 ± 0.0132 | 0.0434 ± 0.0040 | 62.95 |
| RESCAL | 0.1947 ± 0.0063 | 0.0450 ± 0.0046 | 54.83 |

MuRE wins the graph diagnostic under the shared cosine decoder. Its test AP is
0.2773 ± 0.0038 (DeepWalk: 0.2092 ± 0.0015; common-neighbour baseline: 0.2036).
Native relation scores are separate and did not determine this selection.

Node2vec wins the validation preference probe; its test macro-F1 is 0.0502 ±
0.0021. MuRE's test macro-F1 is 0.0527 ± 0.0009. That test ordering does not
override validation-based selection. These are fixed-hyperparameter descriptive
scores, without a significance claim.

Mean random-vector validation macro-F1 is 0.0351; the training-class-prior baseline
is 0.0200. Random effective rank is 63.56, higher than all learned encoders: rank
alone would select uninformative vectors. Graph and preference criteria thus
give different winners. Neither alone decides the best social representation
for group next-POI recommendation.

Complete local artifacts: `outputs/user_graph_euclidean_v2_full/`. All 18 preference
probes were reproduced from saved vectors/labels; means/std were independently
checked. The current suite passes **31 tests**, covering symmetry, hand-calculated
MuRE scoring, relation grouping, same-seed training, collapse, fixed-vocabulary
macro-F1 and isolation of probe test features/labels from fitting.

## Existing POI-derived user method versus the new encoders

`src/compare_user_baselines.py` adds the production weighted hyperbolic midpoint
of a user's top-10 training POIs, with and without co-presence smoothing (beta 1).
It calls `user_tokens.user_signatures` and `smooth_signatures`, rather than
reimplementing aggregation. Smoothing sees **benchmark training pairs only**,
with all relations of a held-out pair removed. Original user IDs are explicitly
mapped to the same 5,134 benchmark rows.

The comparison reuses the exact saved graph queries/candidates, active-user mask,
disjoint probe users, category labels, taxonomy and ridge penalty. Hyperbolic
points are mapped to tangent coordinates for the shared 64-dimensional probe
and cosine decoder. Native hyperbolic-distance scores are retained separately.
This evaluates pre-LLM signatures: it does not compare the trained alignment
adapter, final LLM user tokens, or downstream next-POI recommendations.

The old method has additional input information (POI KG and training visit
histories), while new encoders use social edges only. Thus this is a comparison
of representation strategies, not an isolated causal test of embedding geometry.
The fixed selected POI artifact produces one deterministic baseline; its std is
left undefined rather than duplicating it as three independent seeds. Users
isolated by the social training split can still have usable POI histories in the
old strategy; both all-query and warm-endpoint-only results are saved.

### Provenance gate and current limitation

The shipped `poi_hyperbolic_embs_LLMGPR_murp.npy` lacks its provenance sidecar.
The existing pipeline therefore cannot verify it against the rebuilt graph and
current group-outing exclusions. Strict comparison refuses to run with that
artifact. This gate is retained unchanged; no sidecar has been fabricated.

With a freshly trained matching POI artifact and its sidecar:

```bash
python src/compare_user_baselines.py --poi-embeddings path/to/fresh_poi_embs.npy --out-dir outputs/user_graph_old_method_clean
```

The sidecar, `kg_manifest.json` and `kg_triples.pt` must accompany the artifact
as expected by `validate_poi_artifacts`. Use the run guide's corrected-graph KGE
training and selection steps to produce these files.

A separate, explicitly historical diagnostic was executed with the shipped
artifact:

```bash
python src/compare_user_baselines.py --historical-diagnostic --out-dir outputs/user_graph_old_method_historical_v2
```

| Representation | Validation social-link AP | Validation future-category macro-F1 |
| --- | --- | --- |
| Historical POI-derived signature | 0.0775 | 0.1833 |
| Historical signature + co-presence smoothing | 0.1155 | 0.1667 |
| MuRE social encoder (3-seed mean) | 0.3224 | 0.0493 |
| node2vec social encoder (3-seed mean) | 0.2306 | 0.0560 |

The historical signatures retain substantially more category-preference signal
in this diagnostic; graph encoders are stronger on social-link reconstruction.
These numbers do **not** establish a clean replacement result: the legacy
upstream artifact is unverified and can retain information excluded by the
current guard. Both baseline rows and the overall assessment are marked
`eligible_for_clean_comparison=false`, and no replacement winner is declared.

Outputs include combined `comparison.csv`, `legacy_baselines.csv`, per-baseline
vectors/results, upstream/probe fingerprints, provenance failure and
`assessment.json`. Strict gating, original-ID mapping, production aggregation,
training-only smoothing and native-distance ranking are covered by tests; the
current full suite passes **40 tests**.
