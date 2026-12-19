# Earlier 14-slide presentation guide

This guide and [its PowerPoint](HPML_Final_Presentation_Team28.pptx) describe an
earlier version. The submitted presentation is the
[23-slide PDF](../deliverables/Team28_HPML_Final_Presentation.pdf). The slide
numbers, narration and target times below apply only to the earlier deck.

The deck has 14 slides in presentation order. Target times total **10:00**, including handoffs. Narration and source references are also embedded in the PowerPoint notes.

## Target times

| Slide | Topic | Target time | Cumulative time |
|---|---|---|---|
| 1 | Accelerating World-Model Planning | 0:20 | 0:20 |
| 2 | Planning on PushT | 0:40 | 1:00 |
| 3 | How the planner chooses actions | 0:45 | 1:45 |
| 4 | World model: DINO-WM | 0:30 | 2:15 |
| 5 | Profiling the released planner | 0:40 | 2:55 |
| 6 | Making each rollout cheaper | 0:35 | 3:30 |
| 7 | Systems results and correctness | 1:05 | 4:35 |
| 8 | Ref G: predict around a reference rollout | 0:50 | 5:25 |
| 9 | Draft-and-verify CEM | 0:50 | 6:15 |
| 10 | Why verification matters | 0:30 | 6:45 |
| 11 | Closed-loop evaluation | 0:50 | 7:35 |
| 12 | Planning time and task success | 1:05 | 8:40 |
| 13 | The speed–quality tradeoff | 0:45 | 9:25 |
| 14 | Conclusions | 0:35 | 10:00 |

## Rehearsal focus

- On slide 2, explain the blue pusher and gray object before defining planning time, success rate and speedup. The objective is a sampled goal pose.
- On slide 3, walk once through sampling, prediction and scoring. Explain that the loop repeats 30 times before execution. This accounts for the 9,000 full-model candidate rollouts.
- On slide 4, connect the world-model diagram to the prediction box on slide 3. Define latent features briefly. The model predicts features and remains frozen.
- Use slide 5 to connect the bottleneck to the optimizations. Its right panel times individual five-step rollout calls, not complete CEM plans.
- Use slide 7 for both systems results and correctness. The selected compiled configuration solves 16/16 tasks. The uncompiled FP16 reuse variant solves 15/16. These are distinct variants.
- On slide 9, connect the verification schedule to the full-model work: 10 × 91 + 20 × 46 = 1,830 candidate evaluations, versus 9,000 for full CEM. This is 79.7% fewer. The chart comes from saved counters checked against the planner code.
- On slide 10, explain why verification is still necessary. Its exploratory study uses preliminary checkpoints.
- State the final evaluation protocol on slide 11. Use slide 12 for the six-method numbers and slide 13 to interpret the speed–quality tradeoff.
- Keep the 7.66× systems comparison separate from the 4.80× hybrid comparison. State the 4.5-point success decrease with the latter.
- The model diagrams and the profiling/scaling and tradeoff figures come directly from the supplied report assets. The conceptual planning diagram, tables and two bar charts remain editable.
- Rehearse on the presenting laptop with every participant. Reference details are preparation material, outside the timed script.

## Questions and short answers

**What is a world model?** A learned predictor of how a scene will change after proposed actions. DINO-WM predicts image features and proprioceptive features, rather than generating future RGB images.

**What is a rollout?** One model-predicted future for a candidate action sequence. A five-step rollout chains five model predictions. It is computation inside the planner, before simulator execution.

**What is CEM?** The cross-entropy method searches over action sequences. Each round samples candidates, keeps the lowest-cost ones, and updates the sampling distribution around them. It changes the action search distribution while the world-model weights stay frozen.

**What does the planner actually execute?** The final mean action sequence after the CEM rounds. It can observe the outcome and plan again. The final evaluation allows at most two planning calls per episode.

**What do the PushT images show?** The blue circle is the pusher and the gray T is the object. The task is to match a sampled goal image and simulator state. The fixed green silhouette in the renderer does not necessarily equal the sampled benchmark goal.

**What is 7.66× faster?** A warmed complete CEM planning call in the 16-task systems study, relative to the released planner. The compilation rows use another process with an overlapping FP16 anchor.

**What is 4.80× faster?** Mean core episode planning time on 600 paired episodes, relative to the optimized full CEM baseline. Full CEM averages 12.83 s and hybrid 2.67 s.

**Did quality hold?** Hybrid succeeds on 266/600 episodes versus 293/600 for full CEM, a decrease of 4.5 percentage points. Mean final state distance rises from 57.3 to 60.4. Small equal-success samples do not establish equivalence.

**Why not reduce the candidate count?** The K=150 control reaches 1.95× speedup and 46.7% success. It provides a simple comparison with the faster, lower-success hybrid.

**Is verification exact?** Verified candidates use full-model costs, but the draft can omit good candidates from its shortlist. The screening procedure does not guarantee equivalence to full CEM.

**What is held out?** The draft-data collector excludes the final 500 source training episodes used in the evaluation pool. This does not establish that the released frozen world model never saw those episodes.

**What do the three seeds vary?** Task sampling and CEM randomness. The learned model checkpoints remain fixed.

**What does the timer cover?** Core replan calls, including current-observation encoding and a final diagnostic full-model rollout. It excludes goal setup, observation preprocessing/transfer, simulator execution and logging. Early stopping changes the number of calls.

**What does unmasked attention mean here?** Each frame attends to its allowed prefix of key/value frames through an unmasked kernel call. Frame-causal visibility remains intact.

**Are published checkpoints the original evaluated models?** The report states that the original November 27 checkpoints were not retained. December 17 retrains use the same code, commands and seeds, and match per-task success for seven methods in a 32-task seed-99 check. That check does not repeat the 600-episode evaluation.

**What do the tradeoff plot error bars mean?** One standard deviation of success across the three evaluation seeds. The dashed line is pooled full-planner success. The vertical axis is truncated. These bars are different from paired bootstrap confidence intervals.

**Why is hybrid faster?** It reduces CEM full-model candidate evaluations per plan from 9,000 to 1,830. Saved full-model throughput stays near 1,084–1,085 candidate evaluations/s. Most of the observed gain is consistent with doing less full-model work.

**Did the new CPU checks establish GPU speed or task quality?** No. Seven synthetic CPU cases exercised budget accounting in the actual planner, and 18 saved method/seed counters agreed with the expected budgets. The slide’s counts come from historical GPU records. The reported 4.80× episode speedup and success rates are unchanged.

## Slide-by-slide script

### Slide 1: Accelerating World-Model Planning

Target time: 20 seconds.

We study planning with DINO-WM on PushT. The planner imagines many action sequences before choosing one. We first reduce the cost of each rollout, then use a learned draft to reduce how many full-model rollouts we need.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/README.md
- Team report archive: COMS_6998_HPML_Final_Project_Report.zip; main.tex and assets.tex.

### Slide 2: Planning on PushT

Target time: 40 seconds.

PushT is a visual manipulation task. The blue pusher moves the gray T-shaped object until its pose matches the goal image. These are frames from a recorded rollout. Our goal is to reduce the time spent deciding which actions to take. Planning time measures that computation, while simulator success checks whether the task was achieved. A speedup of four means the baseline needed four times as much planning time. We need both speed and quality to judge an optimization.

Reference detail:

Systems configuration: released DINO-WM PushT model_latest.pth, upstream commit 0a9492fa12044b852ae9e001cc74604b79c8bb0c. Frozen DINOv2 ViT-S/14 encoder (22.1M parameters) and 6-layer, 16-head ViT predictor (20.1M). One RTX 5090 32 GB, AMD Ryzen 9 9950X. Python 3.12.15, PyTorch 2.15.0+cu132, CUDA 13.2, cuDNN 92600, driver 580.142. Images 224×224, 3 frames × 196 tokens, K=300, H=5, frameskip=5, 30 CEM rounds and 30 elites. 16 paired tasks, seed 99, one warmup plan. Synchronized wall-clock planning timer. FP32 baseline with matmul TF32 off and cuDNN TF32 on. These software versions describe the systems benchmark. The goal for the evaluation is a sampled future image and simulator state from a recorded trajectory. It need not equal the fixed green silhouette shown by the environment renderer. These two images illustrate the task rather than a particular final-benchmark trial. Success refers to the simulator criterion relative to the sampled goal state. The final closed-loop study sums core planning calls within an episode, rather than timing simulator execution.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/bench/planbench.py
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/bench/specplan_eval.py
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/smoke/dataset_actions/rollouts.png

### Slide 3: How the planner chooses actions

Target time: 45 seconds.

Before executing anything, the planner searches through possible action sequences. Each candidate contains five action steps. The world model predicts its future state, which we call a rollout, and scores how close it comes to the goal. CEM, the cross-entropy method, keeps the best 30 candidates and samples new candidates around them. It repeats this search for 30 rounds. With 300 candidates per round, that means 9,000 full-model rollouts for one planning call. It then executes the final mean plan. After observing the result, it can plan again. This repeated prediction is the computation we want to speed up.

Reference detail:

This diagram describes full CEM with K=300, 30 rounds and 30 elites, before the learned draft is introduced. Each five-step plan comprises model-level action steps with frameskip 5, giving a flattened action dimension of 50. The world model predicts visual and proprioceptive features rather than rendering future RGB images. The terminal cost adds their mean squared errors to the encoded goal. CEM updates its mean and standard deviation from the elites. The returned action sequence is the final mean, not simply the best sampled sequence. The count of 9,000 concerns the CEM candidate budget and excludes the separate final mean-plan diagnostic. The closed-loop protocol later limits each episode to two planning calls. The model weights stay frozen during planning.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/3a2e4f3/bench/specplan_eval.py
- https://github.com/WT-MM/hpml-wm-planning/blob/3a2e4f3/bench/planbench.py
- Team report archive: COMS_6998_HPML_Final_Project_Report.zip; main.tex and assets.tex.

### Slide 4: World model: DINO-WM

Target time: 30 seconds.

Here is the model inside the prediction box. DINOv2 converts each image into visual features, rather than generating future images. A six-layer transformer uses the last three frames and the proposed actions to predict the next features. Repeating that prediction gives a five-step rollout. The planner scores the last prediction against the goal features. The released model stays frozen. We first optimize its execution on one RTX 5090.

Reference detail:

The terminal objective adds visual-feature MSE and proprioceptive-feature MSE to the goal. The released weights stay fixed. The configuration and synchronized timing protocol are recorded with the problem-and-baseline segment.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mid2_all/results.json
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mid2_all/summary.md
- Team report archive: COMS_6998_HPML_Final_Project_Report.zip; main.tex and assets.tex; figures/fig_pi_worldmodel.pdf.

### Slide 5: Profiling the released planner

Target time: 40 seconds.

Predictor rollouts take 95.5 percent of planning time. Encoding accounts for only 4.3 percent, so caching alone has a limited ceiling. Matrix multiplication and elementwise work dominate the kernel profile. On the right, rollout time grows almost linearly at larger candidate counts. Fused attention, lower precision and reuse make each rollout cheaper. This also motivates the second part of our project: evaluating fewer candidates with the full model.

Reference detail:

Kernel percentages in the supplied report figure are GEMM 58.6%, elementwise 24.0%, softmax 7.8% and memory copy 7.8%. These describe kernel time, whereas the phase chart describes synchronized wall time. They are different denominators. The original report plot uses 20 timed five-step rollout calls after three warm-ups. TF32 and FP16 are alternative variants. At K=300, released and key/value-reuse rollout medians are approximately 2.38 s and 337 ms. These are rollout-call measurements, not full-plan speedups.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mid2_all/summary.md
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mid2_seed99/profile_official.txt
- Team report archive: COMS_6998_HPML_Final_Project_Report.zip; main.tex and assets.tex; figures/fig_profiling.png.

### Slide 6: Making each rollout cheaper

Target time: 35 seconds.

We cache the shared observation encoding and replace explicit attention with fused scaled dot-product attention. We then use faster arithmetic, key/value reuse and compilation. Frame-causal attention lets earlier states remain valid while the context grows. When the window slides, positional embeddings change, so we recompute the affected states. Each change runs around the same frozen checkpoint, and we check its numerical and simulator effects.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/bench/planbench.py

### Slide 7: Systems results and correctness

Target time: 65 seconds.

The table shows median planning time and peak GPU allocation under the same 16-task setup. Fused attention reduces memory, and FP16 cuts runtime further. Reuse with compilation reaches 9.32 seconds, with a 7.66 times speedup calculated from mean latencies. That variant solves all 16 tasks. On checked FP32 inputs, reuse also preserves the features and all 30 elite candidates exactly. The uncompiled FP16 reuse variant solves only 15 tasks, so numerical checks alone do not establish task quality. This is a small quality sample. Compilation startup is excluded, and an overlapping FP16 anchor agrees across the benchmark processes.

Reference detail:

On checked FP32 inputs, key/value reuse has zero maximum feature difference. All 30 elites and the best candidate also agree in the checked batch. Lower precision can still change a borderline planning outcome, as the one FP16 reuse failure shows. We therefore check numerical agreement, candidate ranking and simulator success separately. Numerical checks apply to the checked FP32 inputs and candidate batch, not to every possible input. The best compiled variant and the uncompiled reuse variant are distinct configurations.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mid2_all/results.json
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mid2_all/summary.md
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/probe0_seed99/probe_phase0.json

### Slide 8: Ref G: predict around a reference rollout

Target time: 50 seconds.

Ref G uses one full-model reference rollout at the current CEM mean. A small learned model predicts candidate outcomes as residuals around that reference. It computes 32 scene-dependent basis directions, then cheap coefficients for each candidate. The residual is zero at the mean by construction. Training uses 480 source planning episodes and 92,160 candidate examples, with validation split by source episode. The encoder and full world model stay frozen.

Reference detail:

Updated report: 480 source planning episodes × 6 selected CEM iterations × 32 candidate outcomes gives 2,880 groups and 92,160 examples. Source episodes separate training and validation groups. Training uses normalized residual MSE, and checkpoint selection uses validation Spearman correlation. The full-model reference is exact at the CEM mean because the coefficient network returns zero offset there. Published checkpoints are December 17 retrains; the historical 600-episode evaluation used original fixed v2 models. Draft model: 7,920,032 parameters; AdamW, learning rate 3e-4, weight decay 1e-4, cosine schedule, gradient clipping 2.0. Train for 50 epochs with batches of 16 groups and BF16 autocast. The source-episode split yields 2,598 training groups and 282 validation groups. The report lists 241 s training time on one RTX 5090. Rank choice is also supported by the saved eight-task SVD probe: rank 32 captures 97.2% of squared reference-residual magnitude at the first sampled CEM iteration and 99.4% at the last. These are an oracle analysis using full-model outcomes, not accuracy of the learned draft.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/bench/specplan_models.py
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/bench/train_refg.py
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/bench/collect_cem_data.py
- Team report archive: COMS_6998_HPML_Final_Project_Report.zip; main.tex and assets.tex; figures/fig_pi_refg.pdf.
- https://github.com/WT-MM/hpml-wm-planning/blob/3a2e4f3/results/probe0_seed99/probe_phase0.json

### Slide 9: Draft-and-verify CEM

Target time: 50 seconds.

The hybrid draft scores 1,000 candidates cheaply. DINO-WM verifies 90 per round for the first ten rounds, then 45 for the remaining twenty. The reference adds one candidate evaluation per round. That totals 1,830 full-model evaluations per plan, compared with 9,000 for full CEM, or 79.7 percent fewer. These counts match the saved benchmark counters. CEM uses verified costs, but the shortlist can still omit good actions.

Reference detail:

The new chart is derived from the saved 600-episode evaluation, not a new GPU measurement. Within each method and seed, recorded total_candidates equals planning-call count times the expected per-call CEM budget: full=9000, few150=4500, online=2069, NoRef G=1800, Ref G=1830, scheduled hybrid=1830. All 18 method/seed records agree. Hybrid budget: 10×(90+1)+20×(45+1)=1830. A separate final mean-plan evaluation is timed but excluded from total_candidates. Seven synthetic CPU checks exercise the real plan_one_step implementation with tiny generated world-model features and untrained draft models; these check accounting, not PushT quality or GPU speed. The scheduled hybrid's rollout batch sizes are [1,90] for ten rounds, [1,45] for twenty rounds, followed by [1] for the final diagnostic. These are candidate counts, not numbers of batched function calls. Saved aggregate throughput is about 1084 candidates/s for full and 1085 for hybrid. Mean planning-call latency is 8.304 s versus 1.686 s (4.92×); mean episode latency remains 12.830 s versus 2.673 s (4.80×), because hybrid makes 951 planning calls versus 927 for full across the same 600 episode instances. Counter scope is inside CEM, including references, excluding draft scoring and the final mean-plan diagnostic.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/3a2e4f3/bench/specplan_eval.py
- https://github.com/WT-MM/hpml-wm-planning/blob/3a2e4f3/results/mpc_final_3x200/specplan_eval.json
- Derived analysis: total_candidates / number of step_plan_s entries, checked against the parsed CEM budgets. Input SHA-256: 24fa6b69fde6893303cdf7cfb4496b22ea7b9da2b8fe72ee35d424e9d9f61109.

### Slide 10: Why verification matters

Target time: 30 seconds.

This earlier 32-task study shows why verification matters. Ref G succeeds on 40.6 percent of tasks without verification. Checking 45 candidates raises success to 68.8 percent. The fixed-budget hybrid reaches 78.1 percent, compared with 81.3 percent for full CEM. These are preliminary checkpoints and eager execution. The next slides use the final compiled evaluation protocol.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/spec_h5_all32_clean/specplan_eval.json
- Team report archive: COMS_6998_HPML_Final_Project_Report.zip; main.tex and assets.tex.

### Slide 11: Closed-loop evaluation

Target time: 50 seconds.

The main evaluation compares six methods on 600 paired episodes: 200 for each of three seeds. Each episode allows at most two replans, each with horizon five. All methods share the optimized full-model baseline and task protocol. The seeds vary tasks and planning randomness while checkpoints stay fixed. Timing sums core planning calls and excludes simulation and setup. The published checkpoints are retrains. Their matching 32-task success check does not repeat this historical 600-episode evaluation.

Reference detail:

The fewer-candidate control uses K=150 with 15 elites, preserving the 10% elite fraction. Full CEM uses K=300 and 30 elites. The optimized single-GPU baseline combines observation caching, FP16, KV reuse, frame-wise unmasked attention over allowed key prefixes, and compilation. Source episodes held out from draft training are not necessarily unseen by the released world model. The report states that the original November 27 checkpoints were not retained. Published artifacts are December 17 retrains with the same code, commands and seeds. Per-task success matches the originals for all seven methods on the 32-task seed-99 check. This is not a repeated 600-episode evaluation.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mpc_final_3x200/specplan_eval.json
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/bench/specplan_eval.py
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/bench/mpc_utils.py
- https://forge.coreweave.com/wandb/wesley-maa-columbia-university/hpml-wm-planning/overview
- https://forge.coreweave.com/wandb/wesley-maa-columbia-university/hpml-wm-planning/reports/Team-28-World-Model-Planning-Dashboard--VmlldzoxODQ1NDg0NA
- Team report archive: COMS_6998_HPML_Final_Project_Report.zip; main.tex and assets.tex.

### Slide 12: Planning time and task success

Target time: 65 seconds.

Full CEM averages 12.83 seconds of planning and succeeds on 48.8 percent of episodes. Halving the candidate count gives 1.95 times speedup and 46.7 percent success, providing a useful simple control. Hybrid averages 2.67 seconds, giving 4.80 times speedup with a paired confidence interval of 4.73 to 4.87. Success is 44.3 percent, a decrease of 4.5 percentage points. Mean final state distance rises from 57.3 to 60.4. Peak allocated memory falls from 8.83 to 2.70 gibibytes. The result is a measured speed-quality tradeoff. The following plot makes the speed-quality tradeoff easier to compare across methods.

Reference detail:

Speedup is the ratio of mean episode planning times. The core timer includes current-observation encoding and the final diagnostic full-model rollout. It excludes goal setup, observation preprocessing/transfer, simulator execution and logging. Early stopping changes the number of planning calls. Hybrid peak allocation is 2.70 GiB versus 8.83 GiB for full CEM. Method budgets: Full CEM K=300 with 30 elites; fewer-candidate control K=150 with 15 elites; NoRef G and Ref G screen K=300 and verify m=60; online ridge screens K=1000 and verifies m=60; hybrid screens K=1000 with the 90/45 verification schedule.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mpc_final_3x200/specplan_eval.json
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mpc_final_3x200/log.txt
- Team report archive: COMS_6998_HPML_Final_Project_Report.zip; main.tex and assets.tex.

### Slide 13: The speed–quality tradeoff

Target time: 45 seconds.

The horizontal axis is mean planning time, and the vertical axis is task success. The full planner has the highest observed success. Fewer candidates give a more conservative speedup. Hybrid is fastest, with a 4.5-point success decrease. Ref G improves success by 6.5 points over NoRef G. The error bars show one standard deviation across the three evaluation seeds, not confidence intervals.

Reference detail:

This is the original report figure, rendered from figures/fig_mpc_tradeoff.pdf without changing data, axes, labels or styling. Its success axis is truncated. The dashed line marks pooled full-planner success. Ref G and NoRef G both screen K=300 and verify m=60. Their median core replan times are 1.657 and 1.568 s; architectures share the depth/width/rank family but differ in input projections and reference computation. Reported paired success difference CIs are separate from the plotted seed-standard-deviation bars: hybrid minus full −4.5 points [−7.2, −2.0]; Ref G minus NoRef G +6.5 points [3.7, 9.5].

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mpc_final_3x200/specplan_eval.json
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/bench/specplan_models.py
- Team report archive: COMS_6998_HPML_Final_Project_Report.zip; main.tex and assets.tex; figures/fig_mpc_tradeoff.pdf.

### Slide 14: Conclusions

Target time: 35 seconds.

The systems changes reach 7.66 times speedup on the 16-task study. Against the optimized full planner, hybrid reaches 4.80 times speedup on 600 episodes, with a 4.5-point decrease in success. These are separate comparisons. Reference conditioning improves the draft, while shortlist mistakes remain a quality limitation. Thank you.

Sources:
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mid2_all/summary.md
- https://github.com/WT-MM/hpml-wm-planning/blob/13cb508/results/mpc_final_3x200/log.txt
- Team report archive: COMS_6998_HPML_Final_Project_Report.zip; main.tex and assets.tex.
