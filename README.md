# Accelerating World-Model Planning with Reference-Conditioned Rollouts

COMS 6998 High Performance Machine Learning, Fall 2026, Project Team 28
(Huaiyu Chen, Wesley Maa, Ethan Yang, Rebecca Yu).

This [repository](https://github.com/WT-MM/hpml-wm-planning) benchmarks the official DINO-WM world model and
CEM planner on PushT, systems optimizations and speculative planning. See the
[final tables](docs/final_tables/summary.md) and the [W&B project](https://wandb.ai/wesley-maa-columbia-university/hpml-wm-planning).

## Quickstart with recorded results

From the repository root, use Python 3.9+ to validate the saved measurements and regenerate the tables locally.
This needs only the standard library. See [table regeneration](#regenerate-the-final-evaluation-tables) for
the NumPy command that also reproduces the calculated confidence intervals.

```bash
python3 -S bench/summarize_final.py --output-dir /tmp/hpml-tables
```

## What is measured

In the open-loop systems benchmark, one *plan* is one task with 30 CEM iterations x 300 candidate action sequences x horizon 5 (frameskip 5), top-30 elites,
objective = feature MSE to the goal frame at the last step. These are the CEM settings of the official
`conf/plan_pusht.yaml`. The plan is executed open loop in the PushT simulator and scored with the official success test.
Simulator evaluation and early stopping inside the CEM loop are off, so latency is planning only.

| variant | what changes |
|---|---|
| `official` | DINO-WM as released (commit `0a9492f`), unmodified |
| `cache` | start frame encoded once per plan instead of once per candidate per iteration |
| `cache_sdpa` | `cache` + predictor attention through `F.scaled_dot_product_attention` (same frame-causal mask) |
| `cache_sdpa_fp16` | `cache_sdpa` + fp16 autocast inside the rollout |

Within a PlanBench run, variants plan the same tasks with the same candidate noise on the same GPU.
`bench/planbench.py` applies the variants by patching at run time. The DINO-WM source is unchanged.

## Results

The [final evaluation tables](docs/final_tables/summary.md) also cover unmasked attention, GPU scaling,
the compiled 32-task comparison and closed-loop MPC. MPC compares six methods on 200 episodes per seed
(99, 100, 101). Each episode includes up to two planning calls. The reference is `full` within that evaluation.

The systems ablation uses one RTX 5090, 16 paired tasks, 300 candidates per batch, one warm-up plan and
seed 99 (`results/mid2_all/`, fp32 unless named). Speedups divide **mean** official latency by mean variant latency.

| variant | median plan (s) | peak GPU memory (MiB) | speedup vs official [95% CI] | success |
|---|---|---|---|---|
| `official` | 71.36 | 18508 | 1.00x | 16/16 |
| `cache` | 68.27 | 18599 | 1.05x [1.05, 1.05] | 16/16 |
| `cache_sdpa` | 39.99 | 5217 | 1.78x [1.78, 1.78] | 16/16 |
| `cache_sdpa_tf32` | 27.72 | 5217 | 2.57x [2.57, 2.57] | 16/16 |
| `cache_sdpa_fp16` | 14.28 | 3740 | 5.00x [5.00, 5.00] | 16/16 |
| `fp16_compile` | 13.50 | 3704 | 5.28x [5.28, 5.29] | 16/16 |
| `fp16_reuse` | 10.09 | 9402 | 7.07x [7.07, 7.08] | 15/16 |
| `fp16_reuse_compile` | 9.32 | 8910 | 7.66x [7.66, 7.66] | 16/16 |

`cache_sdpa_tf32` adds TF32 matmul, `*_compile` adds `torch.compile`, and `*_reuse` caches earlier frames' keys and values
across rollout steps. The two compile rows come from a second process on the same card
(`results/mid2c_seed99/`, merged with `bench/merge_runs.py`). The shared `cache_sdpa_fp16` variant
measured 14.28 s and 14.29 s. The earlier four-variant run is in `results/mid_seed99/`.

The predictor rollout is 95.5% of an official plan and its cost is linear in the number of candidates.
Full tables (phase split, profiler kernels, rollout cost vs candidates, equivalence checks):
`results/mid2_all/summary.md`. The mid-point report is `docs/HPML_Midpoint_Report_Team28.pptx` (the course template, filled);
`docs/midpoint_report_text.md` is its text, exported from the deck.

![Median time per plan, speedup, peak memory and tasks solved for each variant](results/mid2_all/summary.png)

![Where the released code spends a plan, and rollout cost against candidates per call](results/mid2_all/scaling.png)

`bench/draftscan.py` is a separate exploration of draft-and-verify scoring.
See [the first scan](results/draft1/summary.md).

## Rerun the GPU benchmarks

1. Use Linux, an NVIDIA GPU and Python 3.12. The systems run recorded Python 3.12.15, PyTorch 2.15.0+cu132
   and CUDA 13.2. Install the matching CUDA build and run `python3 -m pip install -r requirements.txt`.
   The [environment snapshot](results/env_freeze.txt) does not record the version of `accelerate` used for checkpoint loading.
2. Set `HPML_W` to an absolute working directory outside this checkout. Clone
   [DINO-WM](https://github.com/gaoyuezhou/dino_wm) into `$HPML_W/dino_wm` at
   `0a9492fa12044b852ae9e001cc74604b79c8bb0c`. Extract `checkpoints/outputs.zip` and
   `datasets/pusht_noise.zip` from [OSF](https://osf.io/bmw48/) under `$HPML_W/ckpt/outputs/pusht/`
   and `$HPML_W/data/pusht_noise/` respectively. Check that `hydra.yaml` and `checkpoints/model_latest.pth`
   are directly under the model directory. Checkpoint loading also needs the [DINOv2](https://github.com/facebookresearch/dinov2)
   source in the PyTorch Hub cache at `facebookresearch_dinov2_main/`. Use trusted checkpoints only.
3. Start in the project root. Run both systems processes on the same GPU. This creates a fresh output directory
   and repeats the variant lists and profiling settings recorded in the two source files.

```bash
export HPML_W=/absolute/path/to/workspace
export DATASET_DIR="$HPML_W/data" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SDL_VIDEODRIVER=dummy
REPO="$PWD"
OUT="$(mktemp -d "$HPML_W/reproduction.XXXXXX")"
(
  set -e
  cd "$HPML_W/dino_wm"
  python3 "$REPO/bench/planbench.py" --out "$OUT/mid2_seed99" --n-tasks 16 --phase-tasks 1 --profile \
    --variants official,cache_sdpa_fp16,fp16_reuse,cache_sdpa_tf32,cache_sdpa,cache \
    --scaling --scaling-variants official,cache_sdpa,cache_sdpa_tf32,cache_sdpa_fp16,fp16_reuse
  python3 "$REPO/bench/planbench.py" --out "$OUT/mid2c_seed99" --n-tasks 16 --phase-tasks 1 --profile \
    --variants cache_sdpa_fp16,fp16_compile,fp16_reuse_compile
  python3 "$REPO/bench/merge_runs.py" "$OUT/mid2_seed99/results.json" "$OUT/mid2c_seed99/results.json" "$OUT/mid2_all/results.json"
  python3 "$REPO/bench/summarize.py" "$OUT/mid2_all/results.json"
)
```

For the final MPC evaluation, keep the same shell variables. The two trained scorer checkpoints below
are external to this repository. The saved evaluation JSON can be checked without them. The collection
and training code is in `bench/collect_cem_data.py` and `bench/train_refg.py`.

```bash
python3 "$REPO/bench/specplan_eval.py" --out "$OUT/mpc_final_3x200" \
  --methods full,few150,online:k1000:m60,norefg:m60,refg:m60,hybrid:k1000:m90-45 \
  --refg-ckpt "$HPML_W/runs/train_refg_v2_mse/best.pt" --norefg-ckpt "$HPML_W/runs/train_norefg_v2_mse/best.pt" \
  --base-variant fp16_reuse_compile --unmasked --task-source val+heldout --heldout-n 500 \
  --seeds 99,100,101 --n-tasks 200 --goal-H 10 --horizon 5 --n-taken 5 --mpc-steps 2 --early-stop \
  --num-samples 300 --topk 30 --opt-steps 30 --warmup 1
```

## Regenerate the final evaluation tables

Run from the repository root with NumPy (recorded version 1.26.4). The standard-library quickstart above
retains only the confidence intervals already recorded in JSON.

```bash
python3 bench/summarize_final.py --output-dir docs/final_tables --bootstrap
```

The script reads six JSON files under `results/` and writes `summary.md` and five CSVs outside that directory.
Each panel uses its own baseline. Speedup divides the baseline's mean planning time by the method's mean.
The GPU scaling CSV keeps eager and compiled runs separate. The MPC CSV distinguishes episode and step latency.
CSV success rates are fractions, memory is in MiB and `calculated_fields` identifies newly computed statistics.

`--bootstrap` uses the project's paired bootstrap to calculate 95% speedup intervals for the open-loop
systems and GPU comparisons and to verify the recorded SpecPlan and MPC bounds. All inputs are validated
before writing the tables. No GPU, W&B account or experiment execution is needed.

```bash
python3 -m unittest discover -s tests -p 'test_summarize_final.py' -v
```

## Track results with Weights & Biases

`bench/import_wandb.py` imports completed evaluations without loading the model or a GPU. Pass explicit JSON files or
directories containing one supported result file each. Preview the final experiments with only the standard library.

```bash
python -S bench/import_wandb.py --dry-run --results results/mpc_final_3x200 results/spec_v2_compiled32
python -S bench/import_wandb.py --dry-run --results results/sys_2gpu_eager results/sys_2gpu_compile
python -S bench/import_wandb.py --dry-run --results results/mid2_all results/sys_unmasked_seed99
python -S bench/import_wandb.py --dry-run --results results/probe0_seed99 results/draft1
```

| Input | One run per | Measurements and comparisons |
|---|---|---|
| `specplan_eval.json` | Method across all seeds | Separate seed, episode and step tables. Recorded speedup compares pooled mean episode planning times against the first entry in `args.methods`. Both paired 95% confidence bounds are retained. |
| `multigpu.json` | GPU mode | Recorded speedup compares mean task latencies and appears on the multi-GPU run. Both modes include memory for every measured device. |
| `results.json` | Planbench variant | Task, scaling and profiler data. `derived/speedup_vs_official` uses mean latency when the official reference is present. |
| `probe_phase0.json` | Diagnostic file | Self-checks, attention kernels, timings, SVD, oracle ranks and controls. |
| `draftscan.json` | Plan | Derived speedup uses median latency against `full`. The shared scan and recall tables appear once on `full`. |

MPC history uses separate `episode_index` and `step_index` axes across seeds. Each table includes the seed and
within-seed index. The evaluator saves a flat step array without episode IDs. The importer checks that consecutive
step times sum to each episode duration and leaves the flat series intact. Candidate counts
cover full-model evaluations inside CEM. Memory fields ending in `_mb` use MiB. Evaluation files supply no training
history.

For an upload, review the source JSON for private paths and credentials first. Each run retains the original bytes
as an artifact, the file hashes and recorded settings in its config, and import-time W&B timestamps. Automatic
machine capture is disabled. After installing the SDK, use `wandb login` or set `WANDB_API_KEY`.
The upload command requires online mode. Setting `WANDB_MODE=offline` or `disabled` blocks it.
For a project that already has the eight merged systems runs, the following command adds the remaining
20 final comparison runs. For a new project, include `results/mid2_all` in the same list.

```bash
python -m pip install -r requirements-wandb.txt
python bench/import_wandb.py --entity YOUR_USER_OR_TEAM --results \
  results/mpc_final_3x200 results/spec_v2_compiled32 results/sys_2gpu_eager \
  results/sys_2gpu_compile results/sys_unmasked_seed99
```

The default project is `hpml-wm-planning`. Import serially. IDs are deterministic across moves and JSON formatting
changes. Repeating a completed import preserves the original run name and file hashes. Retry an interrupted
import with the original file bytes. If the run already has partial history, inspect it before retrying.
Use `mid2_all` or its original inputs (`mid2_seed99` and `mid2c_seed99`). The importer rejects a batch containing
the merged file and either original to avoid double counting. Separate invocations cannot detect this overlap.
Scaling-only files from `--skip-plans` and partial evaluations are unsupported. Early PlanBench files
without `meta.variant_options` cannot be checked for a missing variant.

The first test command needs only Python. The second uses the pinned W&B SDK offline with temporary files.

```bash
python -S -m unittest discover -s tests -p 'test_import_wandb.py' -v
HPML_WANDB_SDK_TEST=1 WANDB_MODE=offline python -m unittest discover -s tests -p 'test_import_wandb_sdk.py' -v
```

## Credits

World model, planner, simulator and checkpoint: DINO-WM, Zhou et al. 2024 (https://github.com/gaoyuezhou/dino_wm, MIT).
