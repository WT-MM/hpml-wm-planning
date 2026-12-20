# Reproduction

There are two levels. The saved results can be checked on any laptop in a few
seconds. Rerunning the experiments needs a Linux machine with an NVIDIA GPU, the
DINO-WM checkout and its released checkpoint and data.

Commands run from the repository root unless a block changes directory.

## Check the saved results

Use Python 3.12 and `requirements-local.txt`.

```bash
python -m pip install -r requirements-local.txt
python -m unittest discover -s tests -v
python bench/summarize_final.py --output-dir docs/final_tables --bootstrap
python bench/final_results.py --out-dir docs/generated --plot
python tools/analyze_planning_work.py
```

The tests cover the numerical helpers, the result aggregation and the dashboard
importer. `summarize_final.py` rebuilds the tables in `docs/final_tables/` from
the raw files in `results/`. `final_results.py` recomputes every summary value
of the closed-loop evaluation from its per-episode arrays and fails if one
disagrees. `analyze_planning_work.py` counts full-model evaluations per plan.
None of these commands runs the world model.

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
export SDL_VIDEODRIVER=dummy
```

| Location under `$HPML_W` | What goes there |
| --- | --- |
| `dino_wm/` | [DINO-WM](https://github.com/gaoyuezhou/dino_wm) at commit `0a9492fa12044b852ae9e001cc74604b79c8bb0c` |
| `ckpt/outputs/pusht/` | `checkpoints/outputs.zip` from the [DINO-WM OSF page](https://osf.io/bmw48/), so that `hydra.yaml` and `checkpoints/model_latest.pth` sit directly inside |
| `data/pusht_noise/` | `datasets/pusht_noise.zip` from the same page |
| `runs/train_refg_v2_mse/best.pt` | Reference draft checkpoint (see below) |
| `runs/train_norefg_v2_mse/best.pt` | No-reference draft checkpoint (see below) |

Loading the released checkpoint also needs the
[DINOv2](https://github.com/facebookresearch/dinov2) source in the PyTorch Hub
cache, under `facebookresearch_dinov2_main/`. The loader unpickles the
checkpoint, so only use checkpoints you trust.

### Draft checkpoints

The two draft checkpoints behind the saved results were not kept. We retrained
both on December 17 with `bench/train_refg.py` and stored them on the dashboard as the artifacts `refg-v2-retrain` and
`norefg-v2-retrain`. A run with the retrained weights is a new measurement and
will not match the saved numbers exactly.

## Systems benchmark

One plan is one task with 30 CEM iterations of 300 candidates at horizon 5 and
frameskip 5, keeping the top 30. These are the settings in DINO-WM's
`conf/plan_pusht.yaml`. The plan runs open loop in the simulator and is scored
with DINO-WM's success test. Simulator time is not part of the latency.

`bench/planbench.py` applies each variant by patching DINO-WM at run time, so
the DINO-WM source stays unchanged and every variant plans the same tasks with
the same candidate noise.

| Variant | Change |
| --- | --- |
| `official` | DINO-WM as released |
| `cache` | Encode the start frame once per plan |
| `cache_sdpa` | `cache`, with attention through `F.scaled_dot_product_attention` |
| `cache_sdpa_tf32` | `cache_sdpa`, with TF32 matrix multiplication |
| `cache_sdpa_fp16` | `cache_sdpa`, with FP16 autocast in the rollout |
| `fp16_reuse` | `cache_sdpa_fp16`, reusing the keys and values of earlier frames |
| `fp16_unmasked_reuse` | `fp16_reuse`, with one unmasked attention call per frame |
| `*_compile` | The variant with `torch.compile` |

The command below repeats the two processes behind `results/mid2_all/` and
writes to a new directory.

```bash
OUT="$(mktemp -d "$HPML_W/reproduction.XXXXXX")"
cd "$HPML_W/dino_wm"
python "$HPML_REPO/bench/planbench.py" --out "$OUT/mid2_seed99" \
  --n-tasks 16 --phase-tasks 1 --profile \
  --variants official,cache_sdpa_fp16,fp16_reuse,cache_sdpa_tf32,cache_sdpa,cache \
  --scaling --scaling-variants official,cache_sdpa,cache_sdpa_tf32,cache_sdpa_fp16,fp16_reuse
python "$HPML_REPO/bench/planbench.py" --out "$OUT/mid2c_seed99" \
  --n-tasks 16 --phase-tasks 1 --profile \
  --variants cache_sdpa_fp16,fp16_compile,fp16_reuse_compile
python "$HPML_REPO/bench/merge_runs.py" "$OUT/mid2_seed99/results.json" \
  "$OUT/mid2c_seed99/results.json" "$OUT/mid2_all/results.json"
python "$HPML_REPO/bench/summarize.py" "$OUT/mid2_all/results.json"
```

`--profile` saves a PyTorch Profiler table per variant as `profile_<variant>.txt`.

## Closed-loop evaluation

This is the configuration behind `results/mpc_final_3x200/`: six methods, three
seeds and 200 episodes per seed.

```bash
cd "$HPML_W/dino_wm"
python "$HPML_REPO/bench/specplan_eval.py" \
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
output folder.

Three details of this protocol are easy to miss:

- Tasks are sampled with replacement from the validation episodes and the last
  500 training episodes, which the draft never trained on. The 600 episodes are
  therefore not 600 distinct source episodes.
- `--warm-start` is on, but each planning call executes all five planned
  actions, so nothing is left to warm-start the next call from.
- The saved run did not pass `--eval-mode`. Leave it off to match.

## Figures

```bash
python bench/plot_specplan.py \
  --probe-json results/probe0_seed99/probe_phase0.json \
  --eval-v1 results/spec_h5_all32_clean/specplan_eval.json \
  --eval-v2 results/spec_h5_v2_32/specplan_eval.json \
  --mpc-final results/mpc_final_3x200/specplan_eval.json \
  --out-dir artifacts/figures
```

This redraws the plots in `results/figures/`.
