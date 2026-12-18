# DINO-WM planning on PushT

**Speedup = baseline mean planning time / method mean planning time** within each panel. The median and 95th percentile (P95) describe the latency distribution. Times exclude simulation. Peak memory is allocated GPU memory. Distance is the mean final state distance to the goal. All bootstrap intervals use seed 0.

## Systems ablations

Baseline `official` on 16 paired open-loop validation tasks (seed 99). NVIDIA GeForce RTX 5090, PyTorch 2.15.0+cu132, CUDA 13.2.
CEM uses 30 iterations, 300 candidates, top 30, horizon 5 and frameskip 5. Timing excludes 1 warm-up plan per variant.
`fp16_compile` and `fp16_reuse_compile` were timed in `mid2c_seed99`, a separate process on the same GPU and task set as `mid2_seed99`.
First-rollout times including compilation are separate from plan latency for `fp16_compile` (11.848 s) and `fp16_reuse_compile` (9.292 s).
Speedup is calculated from the recorded means. Throughput uses candidates per plan divided by median plan time.
Speedup intervals are calculated with 10,000 paired task bootstrap samples.

| Method | Median plan (s) | Mean plan (s) | P95 plan (s) | Speedup [95% CI] | Cand./s | Peak (MiB) | Success (%) | Mean dist. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `official` | 71.361 | 71.349 | 71.407 | 1.000× [1.000, 1.000] | 126.1 | 18,507.8 | 100.00 | 25.54 |
| `cache` | 68.269 | 68.256 | 68.322 | 1.045× [1.045, 1.046] | 131.8 | 18,598.7 | 100.00 | 26.01 |
| `cache_sdpa` | 39.987 | 39.986 | 40.023 | 1.784× [1.784, 1.785] | 225.1 | 5,217.1 | 100.00 | 26.01 |
| `cache_sdpa_tf32` | 27.723 | 27.721 | 27.739 | 2.574× [2.573, 2.575] | 324.6 | 5,217.1 | 100.00 | 23.16 |
| `cache_sdpa_fp16` | 14.277 | 14.273 | 14.297 | 4.999× [4.996, 5.002] | 630.4 | 3,740.0 | 100.00 | 27.06 |
| `fp16_compile` | 13.502 | 13.502 | 13.523 | 5.284× [5.282, 5.287] | 666.6 | 3,704.5 | 100.00 | 27.67 |
| `fp16_reuse` | 10.091 | 10.090 | 10.114 | 7.071× [7.066, 7.077] | 891.9 | 9,401.9 | 93.75 | 29.13 |
| `fp16_reuse_compile` | 9.318 | 9.315 | 9.326 | 7.660× [7.656, 7.663] | 965.9 | 8,909.9 | 100.00 | 29.13 |

Source `results/mid2_all/results.json` · [CSV](systems.csv)

## Unmasked attention and compilation

Baseline `fp16_reuse` on 16 paired open-loop validation tasks (seed 99). NVIDIA GeForce RTX 5090, PyTorch 2.15.0+cu132, CUDA 13.2.
CEM uses 30 iterations, 300 candidates, top 30, horizon 5 and frameskip 5. Timing excludes 1 warm-up plan per variant.
First-rollout times including compilation are separate from plan latency for `fp16_unmasked_reuse_compile` (14.577 s).
Speedup is calculated from the recorded means. Throughput uses candidates per plan divided by median plan time.
Speedup intervals are calculated with 10,000 paired task bootstrap samples.

| Method | Median plan (s) | Mean plan (s) | P95 plan (s) | Speedup [95% CI] | Cand./s | Peak (MiB) | Success (%) | Mean dist. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16_reuse` | 11.120 | 12.194 | 14.834 | 1.000× [1.000, 1.000] | 809.4 | 9,401.9 | 93.75 | 29.13 |
| `fp16_unmasked_reuse` | 9.192 | 9.193 | 9.206 | 1.326× [1.213, 1.440] | 979.1 | 9,401.9 | 100.00 | 28.45 |
| `fp16_unmasked_reuse_compile` | 8.136 | 8.137 | 8.147 | 1.499× [1.372, 1.626] | 1,106.2 | 8,909.9 | 93.75 | 29.19 |

Source `results/sys_unmasked_seed99/results.json` · [CSV](unmasked.csv)

## GPU scaling, eager

Open-loop PushT validation, 16 paired tasks, seed 99. Baseline `1gpu` within `fp16_unmasked_reuse`.
CEM uses 30 iterations, 300 candidates, top 30 and horizon 5. Peak allocation follows device order cuda:0 / cuda:1, including the idle device in the one-GPU run. The benchmark reads these peaks after simulator evaluation. Only aggregate success and distance were recorded.
Mean time and candidates/s are calculated. Throughput uses candidates per plan divided by median plan time. The two-GPU speedup is recorded. Maximum absolute action difference in the self-check was 1.5884.
Speedup intervals are calculated with 10,000 paired task bootstrap samples.

| Method | Median plan (s) | Mean plan (s) | P95 plan (s) | Speedup [95% CI] | Cand./s | Peak (MiB) | Success (%) | Mean dist. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1gpu` | 11.789 | 11.327 | 13.205 | Ref. | 763.4 | 9,349.2 / 207.0 | 100.00 | 28.45 |
| `2gpu` | 4.490 | 4.722 | 6.379 | 2.399× [2.151, 2.654] | 2,004.4 | 5,617.6 / 4,518.2 | 100.00 | 27.29 |

Source `results/sys_2gpu_eager/multigpu.json` · [CSV](multigpu.csv)

## GPU scaling, compiled

Open-loop PushT validation, 16 paired tasks, seed 99. Baseline `1gpu` within `fp16_unmasked_reuse_compile`.
CEM uses 30 iterations, 300 candidates, top 30 and horizon 5. Peak allocation follows device order cuda:0 / cuda:1, including the idle device in the one-GPU run. The benchmark reads these peaks after simulator evaluation. Only aggregate success and distance were recorded.
Mean time and candidates/s are calculated. Throughput uses candidates per plan divided by median plan time. The two-GPU speedup is recorded. Maximum absolute action difference in the self-check was 1.6243.
Speedup intervals are calculated with 10,000 paired task bootstrap samples.

| Method | Median plan (s) | Mean plan (s) | P95 plan (s) | Speedup [95% CI] | Cand./s | Peak (MiB) | Success (%) | Mean dist. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1gpu` | 7.900 | 7.889 | 7.910 | Ref. | 1,139.2 | 8,857.7 / 207.0 | 93.75 | 29.19 |
| `2gpu` | 3.980 | 3.980 | 4.017 | 1.982× [1.978, 1.986] | 2,261.0 | 5,617.7 / 4,516.3 | 100.00 | 26.44 |

Source `results/sys_2gpu_compile/multigpu.json` · [CSV](multigpu.csv)

## Compiled speculative planning

Baseline `full` on NVIDIA GeForce RTX 5090 with `fp16_reuse_compile` and unmasked attention. Sampling with replacement from `val+heldout` gives 32 paired tasks per method (seed 99).
One planning call per episode with early stopping disabled. Goal horizon 5, planning horizon 5, 5 actions per call and 30 CEM iterations. Timing excludes 1 warm-up episode per method and seed.
Episode time sums the planning calls in each episode. The recorded speedup intervals use 5,000 paired bootstrap samples of episodes. Throughput counts full-model evaluations inside CEM per second of planning.
In method names, `k` gives the candidate pool and `m` the verification budget. A two-part budget switches after the first third of CEM iterations.

| Method | Median episode (s) | Mean episode (s) | P95 episode (s) | Speedup [95% CI] | Full evals/s | Peak (MiB) | Success (%) | Mean dist. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` | 8.086 | 8.414 | 9.644 | 1.000× [1.000, 1.000] | 1,069.6 | 9,039.8 | 78.12 | 29.65 |
| `few150` | 4.010 | 4.008 | 4.022 | 2.100× [2.049, 2.154] | 1,122.8 | 4,640.3 | 78.12 | 31.91 |
| `online:k1000:m60` | 1.882 | 1.885 | 1.901 | 4.465× [4.357, 4.581] | 1,097.8 | 8,410.1 | 68.75 | 34.55 |
| `norefg:m60` | 1.584 | 1.636 | 1.875 | 5.145× [4.951, 5.346] | 1,100.6 | 1,916.9 | 65.62 | 38.71 |
| `refg:m60` | 1.681 | 1.681 | 1.688 | 5.004× [4.882, 5.138] | 1,088.4 | 1,919.5 | 71.88 | 30.74 |
| `hybrid:k1000:m60` | 1.766 | 1.797 | 2.101 | 4.683× [4.500, 4.855] | 1,018.5 | 1,937.1 | 75.00 | 32.88 |
| `hybrid:k1000:m90-45` | 1.671 | 1.671 | 1.687 | 5.037× [4.919, 5.166] | 1,095.4 | 2,762.3 | 81.25 | 28.50 |

Source `results/spec_v2_compiled32/specplan_eval.json` · [CSV](specplan32.csv)

## Closed-loop MPC

Baseline `full` on NVIDIA GeForce RTX 5090 with `fp16_reuse_compile` and unmasked attention. Sampling with replacement from `val+heldout` gives 600 paired episodes per method (200 per seed, seeds 99, 100, 101).
Up to 2 planning calls per episode with early stopping on success. Goal horizon 10, planning horizon 5, 5 actions per call and 30 CEM iterations. Timing excludes 1 warm-up episode per method and seed.
Episode time sums the planning calls in each episode. The recorded speedup intervals use 5,000 paired bootstrap samples of episodes. Throughput counts full-model evaluations inside CEM per second of planning.
Mean latency pools episodes across seeds. Memory is the maximum across seeds.

| Method | Median episode (s) | Mean episode (s) | P95 episode (s) | Speedup [95% CI] | Full evals/s | Peak (MiB) | Success (%) | Mean dist. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` | 16.160 | 12.830 | 17.348 | 1.000× [1.000, 1.000] | 1,083.8 | 9,039.8 | 48.83 | 57.26 |
| `few150` | 7.994 | 6.571 | 8.456 | 1.952× [1.865, 2.024] | 1,075.1 | 4,640.3 | 46.67 | 61.93 |
| `online:k1000:m60` | 3.719 | 3.035 | 3.840 | 4.227× [4.155, 4.300] | 1,091.8 | 8,410.1 | 41.50 | 63.83 |
| `norefg:m60` | 3.131 | 2.769 | 3.222 | 4.634× [4.351, 4.881] | 1,081.3 | 1,916.9 | 36.17 | 68.41 |
| `refg:m60` | 3.294 | 2.715 | 3.458 | 4.725× [4.642, 4.807] | 1,083.9 | 1,919.5 | 42.67 | 63.55 |
| `hybrid:k1000:m90-45` | 3.303 | 2.673 | 3.539 | 4.800× [4.727, 4.871] | 1,085.1 | 2,762.3 | 44.33 | 60.38 |

Planning calls are counted across all seeds. Success SD is the sample standard deviation across evaluation seeds, in percentage points.

| Method | Calls | Median per call (s) | P95 per call (s) | Success SD (pp) |
| --- | ---: | ---: | ---: | ---: |
| `full` | 927 | 8.123 | 9.044 | 2.52 |
| `few150` | 942 | 4.004 | 4.363 | 2.02 |
| `online:k1000:m60` | 961 | 1.863 | 1.939 | 1.73 |
| `norefg:m60` | 998 | 1.568 | 1.621 | 5.69 |
| `refg:m60` | 965 | 1.657 | 1.759 | 1.04 |
| `hybrid:k1000:m90-45` | 951 | 1.662 | 1.804 | 1.53 |

Source `results/mpc_final_3x200/specplan_eval.json` · [CSV](mpc.csv)
