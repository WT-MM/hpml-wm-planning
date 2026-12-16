# Final results: planning speed and task quality

## Research question and conclusion

Can a cheap model conditioned on one full reference rollout reduce DINO-WM
planning cost while retaining task quality? The saved final evaluation supports
a substantial latency reduction, but does not establish equal success.
The hybrid achieves **4.80× lower mean episode planning time** relative to the
optimized full-model baseline, while measured success decreases from **48.8% to
44.3%**. Thus the original goal of at least 1.5× acceleration is met on latency,
but the “same task success” part remains unestablished.

## Methods

The systems baseline caches the initial observation embedding, uses fused
attention, reuses earlier frames' keys and values, splits sliding-window attention
into unmasked per-frame calls, uses fp16 autocast and compiles the predictor.
The final comparison uses this optimized baseline, not the released 71.36-second
planner from the earlier 16-task study.

Reference G predicts a low-rank residual around a full-model reference rollout.
Its candidate coefficients are zero at the reference action by construction.
Draft-and-verify scores the candidate pool cheaply, then evaluates selected
candidates with the full model before updating CEM. Hybrid adds an online ridge
correction fitted to recently verified residuals. It drafts 1,000 candidates,
verifies 90 non-reference candidates in the first ten CEM iterations and 45 in the
remaining twenty, and preserves the exactly scored reference candidate.

Controls include full CEM with 300 or 150 candidates, a draft without reference
conditioning, and online ridge without offline draft training. The no-reference
network has the same configured rank, width and depth, but its input and conditioning
layers differ. Describe it as a comparable architecture baseline rather than
claiming identical parameter counts or exactly equal cost. The saved timings
also differ between the two networks.

## Final evaluation protocol

Source: [`results/mpc_final_3x200/specplan_eval.json`](../results/mpc_final_3x200/specplan_eval.json),
with its historical [`log.txt`](../results/mpc_final_3x200/log.txt).

- One RTX 5090; compiled full rollout with unmasked attention and KV reuse.
- Seeds 99, 100 and 101; 200 sampled tasks per seed and method (600 task instances).
- Dataset source `val+heldout`: validation episodes plus the last 500 training episodes.
  Collection code reserves those training episodes from draft training.
- Goal horizon 10, planning horizon 5, frameskip 5, at most two MPC planning calls.
  Each call executes all five planned actions, with early stopping after success.
- CEM uses 30 iterations, 300 baseline candidates and 30 elites. `few150` uses 150
  candidates and 15 elites. Other method budgets are encoded in their names.
- One warm-up episode per seed and method. Timers synchronize the GPU around the
  planner. Reported episode time sums planning calls and excludes simulator execution,
  loading and goal encoding. Compilation during warm-up is excluded.
- `warm_start=true` is recorded, but `n_taken=horizon=5` consumes the complete plan,
  leaving no action suffix to reuse. Do not attribute these results to warm-start benefits.
- `eval_mode=false` is recorded. The harness does not force the world model into
  evaluation mode; exact behavior depends on the loaded checkpoint. Changing that flag
  defines a new experiment.

Task sampling uses replacement and random offsets. **600 task instances does not
mean 600 unique, independent source episodes.** The JSON stores seeds and arrays,
but not per-task episode/offset identifiers. The code generates a deterministic
shared task list for each seed; the offline audit verifies ordering/counts, not
independently recorded task identities or the provenance of absent training weights.

## Results

The complete generated [table](generated/table.md), [CSV](generated/metrics.csv)
and [metrics JSON](generated/metrics.json) come from `bench/final_results.py`.
The audit recomputes every stored summary value using the original aggregation
function and rejects disagreements. Original result files remain untouched.

| Method | Mean episode planning time (s) | Speedup | Success | Peak allocated GiB |
|---|---:|---:|---:|---:|
| Full, 300 candidates | 12.830 | 1.00× | 293/600 (48.8%) | 8.83 |
| Full, 150 candidates | 6.571 | 1.95× | 280/600 (46.7%) | 4.53 |
| Online ridge, 1,000 drafts / 60 verified | 3.035 | 4.23× | 249/600 (41.5%) | 8.21 |
| No-reference G / 60 verified | 2.769 | 4.63× | 217/600 (36.2%) | 1.87 |
| Reference G / 60 verified | 2.715 | 4.72× | 256/600 (42.7%) | 1.87 |
| Hybrid, 1,000 drafts / 90–45 verified | 2.673 | 4.80× | 266/600 (44.3%) | 2.70 |

Speedup is the **ratio of mean episode planning times**, not the ratio of medians.
The hybrid's 95% interval is [4.73, 4.87], computed by the original paired bootstrap
across task positions (5,000 resamples, seed 0). It is conditional on this task set
and timing protocol; it is not a quality-equivalence interval or an estimate of
variation across machines. Memory means peak PyTorch allocated memory, not total
GPU usage. Historical fields ending in `_mb` actually contain MiB.

Reference G has **6.5 percentage points** higher observed success than NoRef G
(256 versus 217 successes), with slightly lower measured mean episode planning time.
This supports the usefulness of reference conditioning within these tested configurations,
not an isolated causal claim under perfectly matched parameter counts.

Hybrid is **2.46×** faster than `few150` by the ratio of mean episode planning times
(6.571/2.673), with **2.3 percentage points** lower success. Its mean final state
distance is lower (60.4 versus 61.9), but that continuous metric does not reverse
the ordering in task success. Do not call one method uniformly better on quality.

## Earlier evidence and scope

The 16-task open-loop midpoint study showed 7.66× acceleration for combined
systems optimizations. The later unmasked-attention and two-GPU branches contain
additional systems measurements. The learned planner also has 32-task exploratory
results. These studies use different workloads from the 600-task final evaluation.
Keep them in separate tables with their own conditions. In particular, “43× versus
the released planner” divides measurements from different experiments and is not
an apples-to-apples paired final-result claim.

## Limitations and next checks

The evaluation uses one task family, one GPU type, short MPC execution and only
three seeds. Sampling can repeat source episodes. The bootstrap does not account
for clustering by source episode. A fresh, frozen evaluation with recorded task
IDs and a predeclared quality tolerance is needed before claiming quality retention.

The trained Ref G and NoRef G checkpoints, their hashes, exact training commands,
and shard manifests are missing from this checkout. Their paths are recorded in
the final JSON, but a path is not an available artifact. The local integration
checks saved evidence and CPU behavior; reproducing GPU execution still requires
those assets and the simulator environment. See [reproduction](reproduction.md).
