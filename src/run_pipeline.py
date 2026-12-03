"""The whole Foursquare (LLMGPR) pipeline in one command, from the committed graphs:

    0  user tokens   src/user_graph_bench.py     6 user-graph encoders x 3 seeds (CPU); MuRE must win,
                     src/refit_user_mure.py      then MuRE is refit on every training edge
                                                 (docs/USER_GRAPH_EMBEDDINGS.md). Skipped when
                                                 STAGE6B_USER_TOKENS=0.
    1  KGE stage 1   src/kge_bench.py            RotH / RefH / AttH / MuRP x KGE seeds, --save-embs
    2  KGE stage 2   src/kge_alignment_eval.py   the supervisor's rule picks the winning model
    3  install       the winner's embeddings + provenance sidecar -> data/llmgpr/kg_poi/, under the
                     name stage 5 looks for (poi_hyperbolic_embs_LLMGPR[_<model>].npy)
    4  stage 5       src/run_seeds.py            fine-tune + evaluate (sections 11, 11b, 11c, 11d)
                                                 once per seed, then mean +- std

    python src/run_pipeline.py --out-root runs/fsq_v3            # everything
    python src/run_pipeline.py --out-root runs/fsq_v3 --stop-after install

The user-token artifact is written to <out-root>/users/mure/ and handed to stage 5 through
STAGE6B_USER_EMBEDDINGS, so the repo's data/ folder is not touched by it.

Resumable: rerun the same command after an interruption. Finished KGE runs are skipped, stage 2
reruns only when its inputs changed, an installed embedding that is already in place is kept, and
run_seeds.py skips finished seeds (and RESUMEs a seed that stopped mid-training).

Which embedding is installed
----------------------------
Stage 2 decides the MODEL from its seed means (D1 gate, then max purity_aligned@10). Stage 5 reads
ONE embedding file, so within the winning model the KGE run that passes D1 with the highest
purity_aligned@10 is installed (ties: lowest seed). Every stage-5 seed fine-tunes on that same
file, so the stage-5 spread is fine-tuning randomness only, as DATA_SEED already fixes the data.

What it does not decide
-----------------------
Every STAGE6B_* setting except STAGE6B_KGE_MODEL, STAGE6B_OUT_DIR and STAGE6B_USER_EMBEDDINGS
is inherited from the
environment, as for a single run of the notebook (run profile, group set, training on groups, edit
refinement, ...). The values in force are printed at the start. RUN_PROFILE=full needs a >= 40 GB GPU.

Safety
------
- The sidecar written by kge_bench.py is checked against the committed graph before installing
  (same fields as the notebook's validate_poi_artifacts), so a KGE run on another graph is refused.
- <out-root>/stage5/embedding.json records the installed file's sha256. A stage-5 folder that was
  started with different embeddings is refused rather than resumed (its checkpoints and alignment
  were trained against the other table): use a new --out-root.
- Jobs run one after another: one GPU process at a time.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from group_outing_guard import file_sha256  # noqa: E402

MODELS = ("roth", "refh", "atth", "murp")
KGE_SEEDS = (42, 43, 44)
DATASET = "LLMGPR"


def emb_name(model, dataset=DATASET):
    """Stage 5's EMB_FILE rule (notebook config cell): RotH has no suffix."""
    return f"poi_hyperbolic_embs_{dataset}" + ("" if model == "roth" else f"_{model}") + ".npy"


def log(msg):
    print(f"[pipeline {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, log_path=None, env=None):
    """Run a command, streaming its output to the console and (optionally) a log file."""
    log("$ " + " ".join(cmd))
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          bufsize=1, env=env, cwd=ROOT) as p, \
            (open(log_path, "w") if log_path else open(os.devnull, "w")) as f:
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
        rc = p.wait()
    if rc != 0:
        raise SystemExit(f"[pipeline] command failed (exit {rc}): {' '.join(cmd)}"
                         + (f"\n  log: {log_path}" if log_path else ""))


# ── 0 · user tokens (MuRE) ─────────────────────────────────────────────────────────────────────
def users_stage(a, users_dir):
    """Benchmark -> selection -> full-graph MuRE refit, exactly as docs/USER_GRAPH_EMBEDDINGS.md runs
    them; the artifact is validated with the same loader stage 5 uses before the LLM is loaded."""
    bench = os.path.join(users_dir, "benchmark")
    mure_dir = os.path.join(users_dir, "mure")
    emb = os.path.join(mure_dir, f"user_mure_{DATASET}.npy")
    sel_path = os.path.join(bench, "selection.json")
    if os.path.exists(sel_path) and not json.load(open(sel_path)).get("smoke"):
        log("user-graph benchmark: done, skipped")
    else:
        if os.path.isdir(bench):                     # an interrupted run: the bench refuses non-empty dirs
            log(f"user-graph benchmark: removing the incomplete run in {bench}")
            shutil.rmtree(bench)
        run([sys.executable, os.path.join(HERE, "user_graph_bench.py"), "--out-dir", bench],
            log_path=os.path.join(users_dir, "benchmark.log"))
    winner = json.load(open(sel_path))["graph_diagnostic_winner"]
    if winner != "mure":
        raise SystemExit(f"[pipeline] the user-graph benchmark selected {winner!r}, but stage 5's user "
                         "tokens are built for MuRE only (src/mure_user_tokens.py). Look at "
                         f"{bench}/summary.csv; rerun with STAGE6B_USER_TOKENS=0 to train without user tokens.")
    protocol_sha = file_sha256(os.path.join(bench, "protocol.json"))
    if (os.path.exists(emb + ".manifest.json")
            and json.load(open(emb + ".manifest.json")).get("benchmark_protocol_sha256") == protocol_sha):
        log("MuRE refit: done for this benchmark, kept")
    else:
        if os.path.isdir(mure_dir):                  # refit_user_mure.py needs an empty --out-dir
            shutil.rmtree(mure_dir)
        run([sys.executable, os.path.join(HERE, "refit_user_mure.py"), "--benchmark-dir", bench,
             "--out-dir", mure_dir], log_path=os.path.join(users_dir, "refit.log"))
    import pandas as pd
    from mure_user_tokens import load_mure_features
    n_users = 1 + max(int(pd.read_csv(os.path.join(a.data_dir, f"{s}_{DATASET}.csv"),
                                      usecols=["user_id"])["user_id"].max()) for s in ("train", "val", "test"))
    social = os.path.join(ROOT, "data", "social_graph", DATASET)
    load_mure_features(emb, n_users, os.path.join(social, f"social_edges_{DATASET}.csv"),
                       os.path.join(social, f"social_graph_manifest_{DATASET}.json"))
    log(f"MuRE user tokens ready: {emb}")
    return emb


# ── 1 · KGE stage 1 ────────────────────────────────────────────────────────────────────────────
def kge_stage1(a, kge_dir):
    """Same protocol as the KGE comparison job (run.sh): depth weight 1, margin 0.1, early stop
    after 10 epochs without gain, 2,000 validation triples, split seed 42."""
    for seed in a.kge_seeds:                       # seed-major: a stopped job leaves whole seeds
        for model in a.models:
            out = os.path.join(kge_dir, f"{model}_s{seed}.json")
            if os.path.exists(out) and os.path.exists(out[:-5] + "_poi_embs.npy.manifest.json"):
                log(f"KGE {model} seed {seed}: done, skipped")
                continue
            run([sys.executable, os.path.join(HERE, "kge_bench.py"),
                 "--kg-dir", a.kg_dir, "--data-dir", a.data_dir, "--dataset", DATASET,
                 "--model", model, "--epochs", str(a.kge_epochs), "--patience", "10",
                 "--depth-weight", "1.0", "--depth-margin", "0.1", "--max-val", str(a.kge_max_val),
                 "--seed", str(seed), "--split-seed", "42", "--device", a.device,
                 "--out", out, "--save-embs"] + a.kge_extra,
                log_path=out[:-5] + ".log")


# ── 2 · KGE stage 2 ────────────────────────────────────────────────────────────────────────────
def kge_stage2(a, kge_dir):
    prefix = os.path.join(kge_dir, "stage2_selection")
    expected = sorted(f"{m}_s{s}" for m in a.models for s in a.kge_seeds)
    if os.path.exists(prefix + ".json"):
        prev = json.load(open(prefix + ".json"))
        if sorted(r["run"] for r in prev.get("per_run", [])) == expected:
            log("KGE stage 2: selection already made on exactly these runs, skipped")
            return prev
        log("KGE stage 2: previous selection covers other runs -- redoing it")
    run([sys.executable, os.path.join(HERE, "kge_alignment_eval.py"),
         "--runs"] + [os.path.join(kge_dir, f"{r}.json") for r in expected] +
        ["--kg-dir", a.kg_dir, "--dataset", DATASET,
         "--meta", os.path.join(a.data_dir, f"poi_metadata_{DATASET}.csv"),
         "--llm-stats", a.llm_stats, "--out", prefix, "--epochs", str(a.align_epochs),
         "--expected-seeds"] + [str(s) for s in a.kge_seeds] + ["--device", a.device],
        log_path=prefix + ".log")
    return json.load(open(prefix + ".json"))


# ── 3 · install ───────────────────────────────────────────────────────────────────────────────
def pick_run(selection):
    """Winning model (stage 2's carry_forward) -> its D1-passing run with max purity_aligned@10."""
    winner = selection["decision"]["carry_forward"]
    if winner is None:
        raise SystemExit("[pipeline] no KGE model passed the D1 gate -- stage 5 would abort on it. "
                         f"Failed: {selection['decision'].get('failed_d1_gate')}")
    runs = [r for r in selection["per_run"] if r["model"] == winner and r["d1_pass"]]
    if not runs:
        raise SystemExit(f"[pipeline] winner {winner} has no single run passing D1")
    best = sorted(runs, key=lambda r: (-float(r["purity_aligned_at10"]), int(r["seed"])))[0]
    return winner, best


def check_sidecar(emb_path, kg_dir, meta_path):
    """The fields validate_poi_artifacts compares (except the outing policy, which it re-derives
    from the group manifests in stage 5): embedding, triples, KG manifest, metadata."""
    side = json.load(open(emb_path + ".manifest.json"))
    expected = dict(embedding_sha256=file_sha256(emb_path),
                    kg_triples_sha256=file_sha256(os.path.join(kg_dir, "kg_triples.pt")),
                    kg_manifest_sha256=file_sha256(os.path.join(kg_dir, "kg_manifest.json")),
                    metadata_sha256=file_sha256(meta_path))
    bad = [k for k, v in expected.items() if side.get(k) != v]
    if bad:
        raise SystemExit(f"[pipeline] {os.path.basename(emb_path)} was not trained on the committed "
                         f"graph/metadata (mismatch: {bad}). Delete it and rerun stage 1.")
    graph_policy = json.load(open(os.path.join(kg_dir, "kg_manifest.json"))).get("outing_guard_policy")
    if side.get("outing_guard_policy") != graph_policy:
        raise SystemExit("[pipeline] embedding sidecar and KG manifest disagree on the outing guard")
    return side


def install(a, kge_dir, selection):
    winner, best = pick_run(selection)
    src = os.path.join(kge_dir, f"{best['run']}_poi_embs.npy")
    meta = os.path.join(a.data_dir, f"poi_metadata_{DATASET}.csv")
    check_sidecar(src, a.kg_dir, meta)
    dst = os.path.join(a.kg_dir, emb_name(winner))
    sha = file_sha256(src)
    if os.path.exists(dst) and os.path.exists(dst + ".manifest.json") and file_sha256(dst) == sha:
        log(f"install: {os.path.basename(dst)} already holds {best['run']}, kept")
    else:
        shutil.copyfile(src, dst)
        shutil.copyfile(src + ".manifest.json", dst + ".manifest.json")
        log(f"install: {best['run']} -> {dst} (+ sidecar)")
    check_sidecar(dst, a.kg_dir, meta)
    # Stage 5's find() takes the first exact filename under DATA_DIR: there must be only this one.
    dups = [p for p in glob.glob(os.path.join(a.data_dir, "**", emb_name(winner)), recursive=True)
            if os.path.abspath(p) != os.path.abspath(dst)]
    if dups:
        raise SystemExit(f"[pipeline] other files named {emb_name(winner)} under {a.data_dir} would "
                         f"shadow the installed one: {dups}")
    info = dict(winner=winner, run=best["run"], kge_seed=int(best["seed"]), embedding=dst,
                embedding_sha256=sha, purity_aligned_at10=best["purity_aligned_at10"],
                d1_rho=best["d1_rho"], stage1_winner=selection["decision"]["stage1_winner"],
                stages_agree=selection["decision"]["stages_agree"])
    with open(os.path.join(kge_dir, "installed.json"), "w") as f:
        json.dump(info, f, indent=2)
    log(f"KGE winner: {winner} (run {best['run']}, purity_aligned@10 "
        f"{float(best['purity_aligned_at10']):.4f}, D1 {float(best['d1_rho']):+.4f}); "
        f"stage 1 winner {info['stage1_winner']}")
    return info


# ── 4 · stage 5 ───────────────────────────────────────────────────────────────────────────────
def stage5(a, info, stage5_dir, user_emb=None):
    os.makedirs(stage5_dir, exist_ok=True)
    stamp = os.path.join(stage5_dir, "embedding.json")
    if os.path.exists(stamp):
        prev = json.load(open(stamp))
        if prev.get("embedding_sha256") != info["embedding_sha256"]:
            raise SystemExit(f"[pipeline] {stage5_dir} was started with other embeddings "
                             f"({prev.get('run')}); its checkpoints would be resumed against the new "
                             f"table. Use a new --out-root.")
    else:
        with open(stamp, "w") as f:
            json.dump(info, f, indent=2)
    env = dict(os.environ, STAGE6B_KGE_MODEL=info["winner"], STAGE6B_DATASET=DATASET,
               STAGE6B_OUT_DIR=stage5_dir)
    if user_emb is not None:
        env["STAGE6B_USER_EMBEDDINGS"] = user_emb
    run([sys.executable, os.path.join(HERE, "run_seeds.py"), "--out-root", stage5_dir,
         "--seeds"] + [str(s) for s in a.seeds], env=env)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-root", required=True, help="kge/ and stage5/ are written under it")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--kge-seeds", type=int, nargs="+", default=list(KGE_SEEDS))
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="stage-5 seeds (default 42 43 44)")
    p.add_argument("--kge-epochs", type=int, default=150)
    p.add_argument("--kge-max-val", type=int, default=2000)
    p.add_argument("--align-epochs", type=int, default=500, help="stage-2 alignment epochs (stage 5: 500)")
    p.add_argument("--kge-extra", nargs=argparse.REMAINDER, default=[],
                   help="extra kge_bench.py flags (last on the line), e.g. --max-test 5000")
    p.add_argument("--device", default=None)
    p.add_argument("--kg-dir", default=os.path.join(ROOT, "data", "llmgpr", "kg_poi"))
    p.add_argument("--data-dir", default=os.path.join(ROOT, "data", "llmgpr"))
    p.add_argument("--llm-stats", default=os.path.join(ROOT, "data", "llm", "llada_moe_embed_stats.npz"))
    p.add_argument("--stop-after", choices=("users", "kge", "install"), default=None)
    a = p.parse_args(argv)
    if os.environ.get("STAGE6B_DATASET", DATASET) != DATASET:
        p.error(f"this pipeline is the {DATASET} (Foursquare) one; unset STAGE6B_DATASET")
    for var in ("STAGE6B_KGE_MODEL", "STAGE6B_USER_EMBEDDINGS"):
        if os.environ.get(var):
            p.error(f"{var} is set: the pipeline produces it; unset it")
    if a.device is None:
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.seeds is None:
        import seed_summary as SS
        a.seeds = list(SS.SEEDS)
    for path in (a.kg_dir, a.data_dir, a.llm_stats):
        if not os.path.exists(path):
            p.error(f"not found: {path}")

    out_root = os.path.abspath(a.out_root)
    kge_dir, stage5_dir = os.path.join(out_root, "kge"), os.path.join(out_root, "stage5")
    users_dir = os.path.join(out_root, "users")
    os.makedirs(kge_dir, exist_ok=True)
    cfg = {k: v for k, v in sorted(os.environ.items()) if k.startswith("STAGE6B_")}
    log(f"out-root {out_root} | device {a.device} | KGE {a.models} x seeds {a.kge_seeds} | "
        f"stage-5 seeds {a.seeds}")
    log(f"stage-5 settings from the environment (unset = notebook default): {cfg or '{}'}")
    with open(os.path.join(out_root, "pipeline_config.json"), "w") as f:
        json.dump(dict(args=vars(a), stage6b_env=cfg), f, indent=2)

    t0 = time.time()
    user_emb = None
    if os.environ.get("STAGE6B_USER_TOKENS", "1") == "1":
        os.makedirs(users_dir, exist_ok=True)
        user_emb = users_stage(a, users_dir)
    else:
        log("STAGE6B_USER_TOKENS=0: no user tokens, user-graph stage skipped")
    if a.stop_after == "users":
        return log(f"stopped after the user tokens ({(time.time() - t0) / 3600:.2f} h)")
    kge_stage1(a, kge_dir)
    selection = kge_stage2(a, kge_dir)
    if a.stop_after == "kge":
        return log(f"stopped after KGE selection ({(time.time() - t0) / 3600:.2f} h)")
    info = install(a, kge_dir, selection)
    if a.stop_after == "install":
        return log(f"stopped after install ({(time.time() - t0) / 3600:.2f} h)")
    stage5(a, info, stage5_dir, user_emb)
    log(f"pipeline done in {(time.time() - t0) / 3600:.2f} h -- tables in {stage5_dir}")


if __name__ == "__main__":
    main()
