# Reproduction

You can check the saved results on a laptop in a few seconds. Rerunning the
experiments needs a Linux machine with an NVIDIA GPU, the DINO-WM checkout and
its released checkpoint and data.

Commands run from the repository root unless a block changes directory.

## Check the saved results

Use Python 3.12 and `requirements-local.txt`.

```bash
python -m pip install -r requirements-local.txt
python -m unittest discover -s tests -v
python bench/report/summarize_final.py --output-dir docs/tables --bootstrap
python bench/report/final_results.py --out-dir docs/audit --plot
python bench/report/analyze_planning_work.py
```

The tests cover the numerical helpers, the result aggregation and the dashboard
importer. `summarize_final.py` rebuilds the tables in `docs/tables/` from
the raw files in `results/`. `final_results.py` recomputes every summary value
of the closed-loop evaluation from its per-episode arrays and fails if one
disagrees. `analyze_planning_work.py` counts full-model evaluations per plan.
None of these commands runs the world model. The last three rewrite tracked
files in `docs/` in place, and `git diff` should show no change afterwards.

## Set up a GPU machine

The runs were recorded with Python 3.12.15, PyTorch 2.15.0+cu132 and CUDA 13.2
on RTX 5090s. `results/env_freeze.txt` lists every package. Install the matching
CUDA build of PyTorch, then:

```bash
python -m pip install -r requirements.txt
```

The environment snapshot did not record the version of `accelerate`, so
`requirements.txt` uses the version DINO-WM pins (0.26.1).

Pick a working directory outside this checkout and point `HPML_W` at it. The
scripts read everything from there.

```bash
export HPML_REPO=/absolute/path/to/hpml-wm-planning
export HPML_W=/absolute/path/to/workspace
export DATASET_DIR="$HPML_W/data"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export SDL_VIDEODRIVER=dummy   # the simulator renders without a display

git clone https://github.com/gaoyuezhou/dino_wm "$HPML_W/dino_wm"
git -C "$HPML_W/dino_wm" checkout 0a9492fa12044b852ae9e001cc74604b79c8bb0c
python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')"
```

The last line downloads DINOv2 into the PyTorch Hub cache, which loading the
released checkpoint needs.

| Location under `$HPML_W` | What goes there |
| --- | --- |
| `dino_wm/` | [DINO-WM](https://github.com/gaoyuezhou/dino_wm) at commit `0a9492fa12044b852ae9e001cc74604b79c8bb0c` |
| `ckpt/outputs/pusht/` | `checkpoints/outputs.zip` from the [DINO-WM OSF page](https://osf.io/bmw48/), so that `hydra.yaml` and `checkpoints/model_latest.pth` sit directly inside |
| `data/pusht_noise/` | `datasets/pusht_noise.zip` from the same page |
| `runs/train_refg_v2_mse/best.pt` | Reference draft checkpoint (see below) |
| `runs/train_norefg_v2_mse/best.pt` | No-reference draft checkpoint (see below) |

The loader unpickles the checkpoint, so only use checkpoints you trust.

### Draft checkpoints

The two draft checkpoints behind the saved results were not kept. We retrained
both on December 17, 2026 and stored them on the dashboard as the model
artifacts `refg-v2-retrain` and `norefg-v2-retrain`. A run with the retrained
weights is a new measurement and will not match the saved numbers exactly.

To download them:

```bash
wandb artifact get wesley-maa-columbia-university/hpml-wm-planning/refg-v2-retrain:latest \
  --root "$HPML_W/runs/train_refg_v2_mse"
wandb artifact get wesley-maa-columbia-university/hpml-wm-planning/norefg-v2-retrain:latest \
  --root "$HPML_W/runs/train_norefg_v2_mse"
```

To train them instead, collect three sets of CEM rollouts and fit both drafts.
These are the settings recorded with the retrained checkpoints. Each collection
took about 27 minutes on one RTX 5090.

```bash
cd "$HPML_W/dino_wm"
python "$HPML_REPO/bench/planner/collect_cem_data.py" --out "$HPML_W/runs/cem_data_v1" \
  --n-episodes 160 --shard-size 32 --seed 7 --goal-H 5
python "$HPML_REPO/bench/planner/collect_cem_data.py" --out "$HPML_W/runs/cem_data_v2a" \
  --n-episodes 160 --shard-size 32 --seed 17 --goal-H 5
python "$HPML_REPO/bench/planner/collect_cem_data.py" --out "$HPML_W/runs/cem_data_v2b" \
  --n-episodes 160 --shard-size 32 --seed 27 --goal-H 10
DATA="$HPML_W/runs/cem_data_v1,$HPML_W/runs/cem_data_v2a,$HPML_W/runs/cem_data_v2b"
python "$HPML_REPO/bench/planner/train_refg.py" --kind refg --data "$DATA" \
  --out "$HPML_W/runs/train_refg_v2_mse" --epochs 50 --batch-size 16
python "$HPML_REPO/bench/planner/train_refg.py" --kind norefg --data "$DATA" \
  --out "$HPML_W/runs/train_norefg_v2_mse" --epochs 50 --batch-size 16
```

## Systems benchmark

One plan is one task with 30 CEM iterations of 300 candidates at horizon 5 and
frameskip 5, keeping the top 30. These are the settings in DINO-WM's
`conf/plan_pusht.yaml`. The plan runs open loop in the simulator and is scored
with DINO-WM's success test. Simulator time is not part of the latency.

`bench/systems/planbench.py` applies each variant by patching DINO-WM at run time, so
the DINO-WM source stays unchanged and every variant plans the same tasks with
the same candidate noise.

| Variant | Change |
| --- | --- |
| `official` | DINO-WM as released |
| `cache` | Encode the start frame once per plan |
| `cache_sdpa` | `cache`, with attention through `F.scaled_dot_product_attention` |
| `cache_sdpa_tf32` | `cache_sdpa`, with TF32 matrix multiplication |
| `cache_sdpa_fp16` | `cache_sdpa`, with FP16 autocast in the rollout |
| `fp16_compile` | `cache_sdpa_fp16`, with `torch.compile` |
| `fp16_reuse` | `cache_sdpa_fp16`, reusing the keys and values of earlier frames |
| `fp16_unmasked_reuse` | `fp16_reuse`, with one unmasked attention call per frame |
| `fp16_reuse_compile`, `fp16_unmasked_reuse_compile` | The variant with `torch.compile` |

The command below repeats the two processes behind `results/mid2_all/` and
writes to a new directory. The compiled variants ran in a second process.
`cache_sdpa_fp16` runs in both as a check that the two are comparable; it
measured 14.28 s and 14.29 s.

```bash
OUT="$(mktemp -d "$HPML_W/reproduction.XXXXXX")"
cd "$HPML_W/dino_wm"
python "$HPML_REPO/bench/systems/planbench.py" --out "$OUT/mid2_seed99" \
  --n-tasks 16 --phase-tasks 1 --profile \
  --variants official,cache_sdpa_fp16,fp16_reuse,cache_sdpa_tf32,cache_sdpa,cache \
  --scaling --scaling-variants official,cache_sdpa,cache_sdpa_tf32,cache_sdpa_fp16,fp16_reuse
python "$HPML_REPO/bench/systems/planbench.py" --out "$OUT/mid2c_seed99" \
  --n-tasks 16 --phase-tasks 1 --profile \
  --variants cache_sdpa_fp16,fp16_compile,fp16_reuse_compile
python "$HPML_REPO/bench/systems/merge_runs.py" "$OUT/mid2_seed99/results.json" \
  "$OUT/mid2c_seed99/results.json" "$OUT/mid2_all/results.json"
python "$HPML_REPO/bench/systems/summarize.py" "$OUT/mid2_all/results.json"
```

`--profile` saves a PyTorch Profiler table per variant as `profile_<variant>.txt`.

The unmasked-attention and two-GPU runs (`results/sys_unmasked_seed99/`,
`results/sys_2gpu_eager/`, `results/sys_2gpu_compile/`):

```bash
python "$HPML_REPO/bench/systems/planbench.py" --out "$OUT/sys_unmasked_seed99" \
  --variants fp16_reuse,fp16_unmasked_reuse,fp16_unmasked_reuse_compile \
  --n-tasks 16 --phase-tasks 2 --seed 99
python "$HPML_REPO/bench/systems/multigpu_bench.py" --out "$OUT/sys_2gpu_eager" \
  --variant fp16_unmasked_reuse --devices cuda:0,cuda:1
python "$HPML_REPO/bench/systems/multigpu_bench.py" --out "$OUT/sys_2gpu_compile" \
  --variant fp16_unmasked_reuse_compile --devices cuda:0,cuda:1
```

The low-rank probe (`results/probe0_seed99/`) runs with its defaults:

```bash
python "$HPML_REPO/bench/probes/probe_phase0.py" --out "$OUT/probe0_seed99"
```

## Closed-loop evaluation

This is the configuration behind `results/mpc_final_3x200/`: six methods, three
seeds and 200 episodes per seed.

```bash
cd "$HPML_W/dino_wm"
python "$HPML_REPO/bench/planner/specplan_eval.py" \
  --out "$HPML_W/runs/final_reproduction" \
  --methods 'full,few150,online:k1000:m60,norefg:m60,refg:m60,hybrid:k1000:m90-45' \
  --refg-ckpt "$HPML_W/runs/train_refg_v2_mse/best.pt" \
  --norefg-ckpt "$HPML_W/runs/train_norefg_v2_mse/best.pt" \
  --base-variant fp16_reuse_compile --unmasked \
  --task-source val+heldout --heldout-n 500 \
  --seeds 99,100,101 --n-tasks 200 \
  --goal-H 10 --horizon 5 --n-taken 5 --mpc-steps 2 \
  --warm-start --early-stop --num-samples 300 --topk 30 --opt-steps 30 \
  --warmup 1 --ridge-hist 2 --ridge-lam 0.01 \
  --model-name pusht --model-epoch latest --device cuda:0
```

For a quick functional check, use `--seeds 99 --n-tasks 2` and a different
output folder. The single-plan comparison in `results/spec_v2_compiled32/` is
the same command with `--seeds 99 --n-tasks 32 --goal-H 5 --mpc-steps 1`, no
`--early-stop`, and `hybrid:k1000:m60` added to `--methods`.

Three details of this protocol are easy to miss:

- Tasks are sampled with replacement from the validation episodes and the last
  500 training episodes, which the draft never trained on. The 600 episodes are
  therefore not 600 distinct source episodes.
- `--warm-start` is on but has no effect, because each planning call executes
  all five planned actions.
- The saved run did not pass `--eval-mode`. Leave it off to match.

## Figures

```bash
python bench/report/plot_specplan.py \
  --probe-json results/probe0_seed99/probe_phase0.json \
  --eval-v1 results/spec_h5_all32_clean/specplan_eval.json \
  --eval-v2 results/spec_h5_v2_32/specplan_eval.json \
  --mpc-final results/mpc_final_3x200/specplan_eval.json \
  --out-dir artifacts/figures
```

This writes fresh copies of the plots in `results/figures/` to
`artifacts/figures/`, which git ignores.
