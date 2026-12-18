# Earlier integration presentation notes (10 slides)

These notes accompany Ethan's December 16 integration draft. They are retained
for reference and do not match the final 14-slide presentation.

Use [the final PowerPoint](HPML_Final_Presentation_Team28.pptx), merged in PR #10.
Its embedded notes and the [current presentation guide](presentation_guide.md)
contain the current narration and per-slide target times, which total 10:00.
Presenter assignments remain a team decision.

## 1. Accelerating world-model planning

- Introduce the project as reducing the cost of planning with DINO-WM on PushT. The main final result is a speed-quality tradeoff, not a claim of unchanged success.
- The work combines systems optimizations with a learned draft model. This deck is a local final-presentation draft assembled from the team repository; presenter assignments are not assumed.

Sources: WT-MM/hpml-wm-planning; docs/final_results.md

## 2. Can we make planning cheaper while retaining success?

- Cross-entropy method, or CEM, repeatedly samples action sequences, rolls them out through the world model, scores their predicted goals and updates the action distribution.
- At 30 iterations and 300 candidates, the baseline evaluates 9,000 candidate sequences per planning call. Repeating expensive prediction dominates the workload.
- The strategy has two layers: reduce the cost of each exact rollout, then reduce how many candidates need exact rollouts.

Sources: bench/planbench.py; bench/specplan_eval.py

## 3. Prediction dominates the baseline planning cost

- These phase shares come from an instrumented pass in the earlier 16-task open-loop study on an RTX 5090.
- Prediction takes 95.5% of the official planner time. Caching observations alone therefore has a limited ceiling.
- This profile motivates fused attention, mixed precision and frame reuse before introducing learned drafts.

Sources: results/mid2_all/summary.md (instrumented official pass)

## 4. Systems optimizations established a stronger baseline

- The earlier systems comparison reduced median plan latency from 71.36 seconds to 9.32 seconds, a 7.66-fold reduction.
- These selected rows illustrate the progression. The full table also includes caching, TF32, compile-only and reuse-only variants.
- All selected rows achieved 16 out of 16 success in that small workload. This does not imply equal quality on the harder final evaluation.
- The final evaluation adds unmasked frame attention and uses a different task workload. Do not multiply the speedups or present a paired 43-fold final claim.

Sources: results/mid2_all/summary.md

## 5. Hybrid drafts cheaply, then verifies with the full model

- First, compute one full-model reference rollout. The learned model predicts a low-rank residual around that rollout; the residual is zero at the reference action by construction.
- Score 1,000 draft candidates cheaply, then verify selected candidates with the full world model. The exact reference candidate remains available.
- Hybrid verifies 90 non-reference candidates in the first ten CEM iterations and 45 in the remaining twenty. It adds ridge correction from recently verified residuals.
- CEM updates still use verified costs. Approximate ranking can miss good candidates, so exact verification does not guarantee identical planning outcomes.

Sources: bench/specplan_eval.py; bench/specplan_models.py; bench/specplan_math.py

## 6. Final evaluation compares all methods on one protocol

- The final saved evaluation uses three seeds, 99 through 101, with 200 sampled task instances per seed and method.
- Each task has at most two MPC calls, horizon five and five actions taken per call. Early stopping after success affects how many calls contribute to episode time.
- Reported episode planning time sums GPU-synchronized planner calls. It excludes simulation, loading, goal encoding and warm-up compilation.
- Tasks sample validation and held-out training episodes with replacement and random offsets. Six hundred instances are not six hundred unique independent episodes.
- The saved file lacks explicit task IDs and checkpoint hashes. The audit checks seed/order/count alignment and summary consistency, not absent training provenance. eval_mode is false; full plans are consumed despite the warm_start flag.

Sources: results/mpc_final_3x200/specplan_eval.json; docs/reproduction.md

## 7. Hybrid reduces time and memory, with lower success

- Hybrid uses 2.673 seconds of mean episode planning time versus 12.830 seconds for optimized full CEM: 4.80-fold speedup.
- Success falls from 293 of 600 tasks to 266 of 600, or 48.8 to 44.3 percent: a 4.5 percentage-point drop.
- Peak allocated GPU memory drops from 8.83 to 2.70 GiB. This is PyTorch allocated memory, not total device usage.
- The 95 percent paired-bootstrap speedup interval is 4.73 to 4.87, conditional on this task set and timing protocol. It does not establish quality equivalence.

Sources: docs/generated/metrics.json; results/mpc_final_3x200/specplan_eval.json

## 8. The practical choice is a speed–quality tradeoff

- Compared with full CEM at 150 candidates, Hybrid is 2.46 times faster by the ratio of means, with 2.3 percentage points lower success.
- The charts use identical method ordering. Success uses the full zero-to-one-hundred-percent scale to avoid exaggerating differences.
- Reference G separately improves observed success over NoRef G by 6.5 percentage points. Their rank, width and depth are comparable, but their parameter counts and timings are not identical.
- The practical choice depends on the acceptable success loss. These results do not select a universal winner.

Sources: docs/generated/metrics.json; docs/final_results.md

## 9. Quality retention still needs stronger evidence

- The original latency target is met on this workload, but equal task success is not established.
- The evaluation is short-horizon PushT on one GPU type with three seeds. Repeated source episodes limit effective independence; the bootstrap is not cluster-aware.
- The checkout contains logs and results but not the trained draft checkpoints, hashes or shard manifests. The integration was checked on CPU and does not reproduce the original CUDA experiment.
- Next validation should freeze unique task identifiers, archive checkpoints and training provenance, and predeclare the acceptable quality margin before a fresh GPU evaluation.

Sources: docs/final_results.md; docs/reproduction.md

## 10. Faster planning is feasible; retained success is unresolved

- Close with the measured comparison against the already optimized full-model baseline: 4.80 times lower mean episode planning time and 2.70 GiB peak allocated memory.
- Always state the quality qualification in the same breath: success is 44.3 percent versus 48.8 percent.
- The local handoff includes audited metrics, the implementation integration, reproduction instructions and an offline results demo. The demo reads saved results; it does not simulate a fresh robot rollout.
- If asked what remains, prioritize a fresh frozen evaluation with task IDs, archived checkpoints and a predeclared quality tolerance.

Sources: docs/final_results.md; docs/demo.md
