# Systems benchmarks and reproduction

Commands below run from the repository root unless stated otherwise.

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

The [final evaluation tables](final_tables/summary.md) also cover unmasked attention, GPU scaling,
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

![Median time per plan, speedup, peak memory and tasks solved for each variant](../results/mid2_all/summary.png)

![Where the released code spends a plan, and rollout cost against candidates per call](../results/mid2_all/scaling.png)

`bench/draftscan.py` is a separate exploration of draft-and-verify scoring.
See [the first scan](../results/draft1/summary.md).

## Rerun the GPU benchmarks

1. Use Linux, an NVIDIA GPU and Python 3.12. The systems run recorded Python 3.12.15, PyTorch 2.15.0+cu132
   and CUDA 13.2. Install the matching CUDA build and run `python3 -m pip install -r requirements.txt`.
   The [environment snapshot](../results/env_freeze.txt) does not record the version of `accelerate` used for checkpoint loading.
   The requirements file uses the upstream compatibility pin, `accelerate==0.26.1`,
   rather than a verified historical version.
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

For the final MPC evaluation, use the complete command and asset checklist in
[reproduction.md](reproduction.md).
