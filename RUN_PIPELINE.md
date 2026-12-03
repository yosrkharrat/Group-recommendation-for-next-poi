# Running the Foursquare pipeline end to end

One command trains everything from the committed graphs: the MuRE user embeddings, the four
hyperbolic KGE models, the choice of the winner, and the LLaDA-MoE fine-tune (with ME-DLM edit refinement) over seeds
42, 43 and 44. No saved embeddings or checkpoints are needed.

## Requirements

- A GPU with **at least 40 GB** (A100 / H100 / L40S). The full stage-5 run refuses smaller cards.
- Branch `foursquare-v3`, Python 3.10+, CUDA PyTorch.
- A Hugging Face token (read access is enough; the model is public, the token avoids rate limits).

## Setup

```bash
git clone -b foursquare-v3 https://github.com/yosrkharrat/Group-recommendation-for-next-poi.git
cd Group-recommendation-for-next-poi
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your CUDA
pip install -r requirements.txt
export HF_TOKEN=hf_...          # or put HF_TOKEN=... in a .env file at the repo root
```

## Run

```bash
python src/run_pipeline.py --out-root runs/fsq_v3
```

It runs, in order, and prints what it is doing:

| Step | What | Output |
| --- | --- | --- |
| 0 | User tokens: 6 user-graph encoders × 3 seeds on CPU (a few minutes), MuRE must win, then MuRE is refit on every training edge (`src/user_graph_bench.py`, `src/refit_user_mure.py`) | `runs/fsq_v3/users/` |
| 1 | KGE training: RotH, RefH, AttH, MuRP × seeds 42, 43, 44 (`src/kge_bench.py`) | `runs/fsq_v3/kge/<model>_s<seed>.json`, `.npy`, `.npy.manifest.json` |
| 2 | Winner selection: D1 gate, then max purity after alignment (`src/kge_alignment_eval.py`) | `runs/fsq_v3/kge/stage2_selection.json` |
| 3 | Installs the winner's embeddings where stage 5 reads them (`data/llmgpr/kg_poi/`) | `runs/fsq_v3/kge/installed.json` |
| 4 | Stage 5 for each seed (`src/run_seeds.py` → `notebooks/stage5_lbsn_finetune.ipynb`) | `runs/fsq_v3/stage5/seed_<seed>/`, executed notebook included |

At the end it prints the mean ± std tables and writes them to `runs/fsq_v3/stage5/`:
`main_results_LLMGPR.csv` (sections 11 / 11b), `comparison_protocol_LLMGPR.csv` (11c, the
paper's comparison tables) and `edit_refine_LLMGPR.csv` (11d: slot 0, draft, edit steps).

The user-token step takes a few minutes on CPU. The KGE part took about 6–7 h for the 12 runs on a single GPU in November. Stage 5 is several
hours per seed.

## If it stops

Run **the same command again**. Finished KGE runs are skipped, the selection and the install are
kept, finished seeds are skipped, and a seed that stopped mid-training resumes from its last
checkpoint. Start a new `--out-root` only to start over.

## Settings

Every `STAGE6B_*` variable you export is passed to stage 5 unchanged, exactly as for a single
notebook run, and the values in force are printed at the start and saved in
`runs/fsq_v3/pipeline_config.json`. Unset variables take the notebook's defaults. The pipeline sets
only `STAGE6B_KGE_MODEL` (the winner), `STAGE6B_USER_EMBEDDINGS` (the refit MuRE file) and
`STAGE6B_OUT_DIR`; do not set those yourself. `STAGE6B_USER_TOKENS=0` skips step 0 and trains
without user tokens.

Useful flags: `--stop-after users`, `--stop-after kge` (only train and choose the KGE), `--stop-after install`,
`--seeds 42` (one stage-5 seed). `python src/run_pipeline.py --help` lists the rest.

## Send back

The whole `runs/fsq_v3/` folder without checkpoints is enough:
`users/benchmark/*.json`, `users/*.log`, `kge/*.json`, `kge/*.log`, `stage5/*.csv`, `stage5/seed_*/*.json` and `stage5/seed_*/*.ipynb`.
