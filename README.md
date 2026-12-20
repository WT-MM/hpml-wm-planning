# HPML Final Project: Accelerating World-Model Planning with Reference-Conditioned Rollouts

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
>
> **Semester:** Fall 2026
>
> **Instructor:** Dr. Kaoutar El Maghraoui

## Team Information

- **Team ID:** 28
- **Members**:
  - Harris Chen (hhc2137, GitHub: Harris-Chen0): Final presentation and guide, analysis of full-model work per plan, submission documents
  - Wesley Maa (wm2505, GitHub: WT-MM): Benchmark harness and systems optimizations, reference draft and hybrid planner, training and closed-loop evaluation
  - Ethan Yang (ey2419, GitHub: ey2419): Integration and validation of the final results, results audit, README and reproduction notes
  - Rebecca Yu (rjy2109, GitHub: rebeccayu2015): Experiment tracking and dashboard, reproducible result tables, final report

### Contribution Statements

- **Harris Chen:** I added the planning-work analysis (`bench/report/analyze_planning_work.py`) and validation checks comparing full CEM’s 9,000 full-model evaluations per plan with hybrid’s 1,830. I also prepared and revised the final presentation and speaker notes, and helped clarify the project’s results and submission documentation.
- **Wesley Maa:** I built the benchmark harness and the systems optimizations (`bench/systems/planbench.py`, `bench/systems/multigpu_bench.py`): observation caching, fused attention, reduced precision, key-value reuse, unmasked frame-wise attention, compilation, and the two-GPU candidate split, with the profiling and numerical-agreement checks. I designed and implemented the reference draft, online ridge, and hybrid planners (`bench/planner/specplan_models.py`, `bench/planner/specplan_eval.py`), collected the training data and trained the draft models (`bench/planner/collect_cem_data.py`, `bench/planner/train_refg.py`), and ran the single-plan and 600-episode closed-loop evaluations. My work focused on the profiling, optimization, and measurement portions of the performance workflow.
- **Ethan Yang:** I integrated the team’s benchmark and evaluation code and added a script to validate the recorded experimental results (`bench/report/final_results.py`). I also added numerical consistency tests, organized the README, and updated the reproduction instructions (`docs/reproduction.md`). My work focused on the integration, validation, and reproducibility portions of the performance workflow.
- **Rebecca Yu:** I extended the W&B importer to log our final experiments (`bench/report/import_wandb.py`, `bench/report/wandb_results.py`) and built the W&B dashboard to visualize and compare results. I wrote a script to validate and reproduce our results tables (`bench/report/summarize_final.py`), added tests, updated the reproduction instructions, and drafted the final report. My work focused on the re-measurement, validation, and explaining the results portions of the performance workflow.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | [WT-MM/hpml-wm-planning](https://github.com/WT-MM/hpml-wm-planning) |
| Experiment-tracking dashboard | [W&B project](https://wandb.ai/wesley-maa-columbia-university/hpml-wm-planning) |
| Final report | [Report PDF](deliverables/Team28_HPML_Final_Report.pdf) |
| Final presentation | [Slides PDF](deliverables/Team28_HPML_Final_Presentation.pdf) |
| Midpoint report | [Slides](deliverables/Team28_HPML_Midpoint_Report.pptx) |

## 1. Problem Statement

DINO-WM is a visual world model that plans by simulating candidate action
sequences. We reduce its planning latency on PushT, a 2D block-pushing task,
while trying to keep task success. To choose one plan, the released planner
runs the cross-entropy method (CEM) for 30 iterations of 300 candidates. That
is 9,000 full-model rollouts and takes 71 s on an RTX 5090. We first make each
rollout faster, and then use a small draft model to screen candidates so that
the full model evaluates far fewer of them.

## 2. Model and Setup

- **Model:** the released DINO-WM PushT checkpoint, with a DINOv2 ViT-S/14
  encoder and a ViT predictor of 6 layers and 16 heads over a context of 3
  frames of 196 tokens each.
- **Framework:** Python 3.12.15, PyTorch 2.15.0+cu132 and CUDA 13.2
  ([package list](results/env_freeze.txt)).
- **Dataset:** PushT (`pusht_noise.zip`) from the [DINO-WM OSF page](https://osf.io/bmw48/).
  It is not redistributed here.
- **Upstream code:** [DINO-WM](https://github.com/gaoyuezhou/dino_wm) at commit
  `0a9492fa12044b852ae9e001cc74604b79c8bb0c`. Our scripts patch it at run time
  and never edit the checkout.
- **Hardware:** one NVIDIA RTX 5090 for every headline number. The two-GPU
  comparison uses two.

## 3. Baseline, Bottleneck and Optimizations

**Baseline.** The released planner (`official`) takes **71.35 s per plan**,
peaks at **18.1 GiB** of GPU memory, and solves all 16 tasks of the open-loop
benchmark.

**Bottleneck.** Candidate rollouts in the predictor take **95.5%** of planning
time; encoding the observation takes 4.3%
([phase timings](results/mid2_all/summary.md)). In the
[profiler table](results/mid2_seed99/profile_official.txt), matrix
multiplications in the linear and attention layers are 59% of GPU time among
the top kernels.

**Systems optimizations.** Each row builds on the one above it. Speedups are
mean time per plan against `official` and exclude one-time compilation.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| All candidates share the starting observation. | Cache its embeddings once per plan. | A small saving from skipping repeated encoding. | 68.26 s (1.05×) |
| Storing the full attention matrix costs time and memory. | Use fused scaled dot-product attention. | Less memory traffic and lower peak memory. | 39.99 s (1.78×), 5.1 GiB peak |
| Matrix multiplications dominate GPU time. | Run in TF32 or FP16. | Faster matrix multiplications on Tensor Cores. | TF32 27.72 s (2.57×), FP16 14.27 s (5.00×) |
| Earlier frames do not change as the context grows. | Reuse their attention keys and values. | Compute only the new tokens. | 10.09 s (7.07×), 9.2 GiB peak |
| Input shapes are fixed. | Compile the predictor with `torch.compile`. | Faster rollouts after the one-time compile. | **9.31 s (7.66×)**, 16/16 solved |

In separate runs, one unmasked attention call per frame plus compilation is
1.50× faster than FP16 with reuse, and splitting candidates across two GPUs is
another 1.98×. The tables are in [`docs/tables/summary.md`](docs/tables/summary.md).

**Draft planning.** Faster rollouts still leave 9,000 of them per plan. In each
CEM iteration, the hybrid planner runs the full model on one reference action
sequence. A small draft model then scores 1,000 candidates relative to that
reference, and the full model verifies only the best 90 of them, or 45 after
the tenth iteration. A ridge regression fitted during planning to the verified
candidates corrects the draft. This comes to 1,830 full-model rollouts per plan.

Our target was a 1.5× speedup over the fully optimized planner at unchanged
task success. The hybrid planner is 4.80× faster, but success drops from 48.8%
to 44.3%, so it meets the speed target and misses the success target.

## 4. Results Summary

Closed-loop control on 600 episodes, the same for every method. The baseline is
the full planner with all the systems optimizations of Section 3. The optimized
method is the hybrid planner.

| Metric | Baseline | Optimized | Change |
| --- | ---: | ---: | --- |
| Task success | 48.8% (293/600) | 44.3% (266/600) | −4.5 points |
| Mean planning time per episode | 12.83 s | 2.67 s | 4.80× faster (95% CI 4.73–4.87) |
| Median planning time per episode | 16.16 s | 3.30 s | 4.89× faster |
| Peak allocated GPU memory | 8.83 GiB | 2.70 GiB | 3.3× lower |

| Method | What it does | Time (s) | Speedup | Success |
| --- | --- | ---: | ---: | ---: |
| Full planner | CEM with 300 candidates, all scored by the full model | 12.83 | 1.00× | 48.8% |
| Fewer candidates | The same with 150 candidates | 6.57 | 1.95× | 46.7% |
| Online ridge | No trained draft; a ridge regression fitted during planning scores 1,000 candidates and the full model verifies 60 | 3.04 | 4.23× | 41.5% |
| No-reference draft | A trained draft that sees no reference rollout; 60 verified | 2.77 | 4.63× | 36.2% |
| Reference draft | A trained draft conditioned on the reference rollout; 60 verified | 2.72 | 4.72× | 42.7% |
| Hybrid | Reference draft with the online ridge correction | 2.67 | 4.80× | 44.3% |

**Measurement method.** Seeds 99, 100 and 101 with 200 tasks per seed, sampled
with replacement. One warm-up episode per seed and method is discarded. Timers
synchronize the GPU around each planning call. Episode time sums up to two
planning calls and leaves out the simulator; an episode stops after the first
call if the task is solved, which is why means are below medians. The interval
is a paired bootstrap with 5,000 resamples. Success rates do not compare with
Section 3, because here the goal is 10 steps away instead of 5.

Raw file: [`results/mpc_final_3x200/specplan_eval.json`](results/mpc_final_3x200/specplan_eval.json).

## 5. Repository Structure

```text
.
├── bench/
│   ├── systems/    # released planner, systems optimizations, two-GPU split
│   ├── probes/     # numerical checks and the low-rank probe
│   ├── planner/    # draft models, training, planner evaluation
│   └── report/     # result tables, audit, figures, dashboard import
├── tests/          # unit tests; no GPU needed
├── results/        # raw output of every GPU run, with an index
├── docs/           # reproduction guide, dashboard notes, generated tables
├── deliverables/   # final report, final slides, midpoint slides
└── requirements*.txt
```

[`results/README.md`](results/README.md) says what each result folder holds and
which report table it feeds. Compared with the course template, `bench/` takes
the place of `src/` and `scripts/`, and each result file records its run
settings in place of a `configs/` folder.

## 6. How to Reproduce

[`docs/reproduction.md`](docs/reproduction.md) has every command. In short:

### 6.1 Environment

```bash
git clone https://github.com/WT-MM/hpml-wm-planning.git
cd hpml-wm-planning
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-local.txt
```

This is enough for the tests and tables. Rerunning experiments needs Linux, an
NVIDIA GPU, the CUDA build of PyTorch above and `requirements.txt`.

### 6.2 Data

Download `datasets/pusht_noise.zip` and `checkpoints/outputs.zip` from the
[DINO-WM OSF page](https://osf.io/bmw48/) into a workspace outside this
checkout, as in the [setup table](docs/reproduction.md#set-up-a-gpu-machine).

### 6.3 Baseline and Optimized Runs

- [Systems benchmark](docs/reproduction.md#systems-benchmark): the released
  planner and the systems optimizations.
- [Closed-loop evaluation](docs/reproduction.md#closed-loop-evaluation): the
  full planner and the five alternatives.

The draft checkpoints behind the saved results were not kept. Retrained ones are
dashboard artifacts (`refg-v2-retrain`, `norefg-v2-retrain`), so a rerun is a
new measurement and will not match the saved numbers exactly.

### 6.4 Evaluation

The closed-loop command scores success in the simulator. To check the saved
results without a GPU:

```bash
python bench/report/final_results.py --out-dir /tmp/hpml-audit
python bench/report/analyze_planning_work.py
python -m unittest discover -s tests
```

### 6.5 Profiling

`bench/systems/planbench.py --profile` saves a PyTorch Profiler table per
variant. The saved tables are in [`results/mid2_seed99/`](results/mid2_seed99/)
and [`results/mid2c_seed99/`](results/mid2c_seed99/).

### 6.6 Quickstart: Headline Result

```bash
python3 -S bench/report/summarize_final.py --output-dir /tmp/hpml-tables
```

This rebuilds every result table from the saved measurements using only the
standard library. Section 4 is under **Closed-loop MPC** in
`/tmp/hpml-tables/summary.md`.

## 7. Experiment Tracking

- **Dashboard:** [W&B project](https://wandb.ai/wesley-maa-columbia-university/hpml-wm-planning), public.
- **Platform:** Weights & Biases, which redirects to CoreWeave Forge.
- **Comparison view:** [Team 28 dashboard report](https://forge.coreweave.com/wandb/wesley-maa-columbia-university/hpml-wm-planning/reports/Team-28-World-Model-Planning-Dashboard--VmlldzoxODQ1NDg0NA).
- **Baseline and optimized runs:** `historical-mpc_final_3x200-full` and
  `historical-mpc_final_3x200-hybrid:k1000:m90-45`, linked from the
  [tracking notes](docs/experiment_tracking.md).

Runs were imported from `results/` after the experiments finished, so dashboard
timestamps are import times.

## 8. Correctness, Trade-offs and Observations

**Candidate agreement.** `bench/systems/planbench.py` runs the released planner
and each variant on the same 300 candidates and compares them. In the
[saved check](results/mid2_all/results.json), every variant picks the same top
30 candidates as the baseline and the same best one. With compiled FP16 and
key-value reuse, candidate costs differ from the baseline's by at most 0.00394,
where the costs themselves range over 1.37.

**Observations.**

- **Observation caching** gives only 1.05×, because encoding is 4.3% of the
  baseline's time.
- **Key-value reuse** trades memory for time: 14.27 s to 10.09 s per plan, and
  3.7 to 9.2 GiB peak.
- **Agreeing on one batch does not guarantee the same plan after 30
  iterations.** Compiled FP16 with reuse solves all 16 open-loop tasks, but the
  mean final distance to the goal rises from 25.54 to 29.13.
- **The draft costs some success.** The hybrid planner solves 17 episodes the
  full planner misses and misses 44 that it solves. The full model can only
  verify candidates that survive the draft's screening.
- **Reference conditioning helps:** 42.7% success against 36.2% for a draft of
  the same size without a reference, at about the same cost.

![Open-loop benchmark on 16 PushT tasks: median planning time, speedup, peak GPU memory and tasks solved for each variant](results/mid2_all/summary.png)

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude (Anthropic) | Technical clarification, implementation assistance, exploratory speculative planning, debugging, numerical validation, experiment tracking, visualization, and documentation | Benchmark scripts (bench/systems/planbench.py, bench/probes/draftscan.py, bench/systems/summarize.py, bench/report/import_wandb.py), tests, README | GPU benchmark measurements, numerical agreement checks, simulator evaluations, and automated tests |
| OpenAI Codex | Code review, implementation assistance, debugging, W&B integration, planning-work analysis, presentation preparation, and reproducibility documentation | Benchmark and experiment-processing scripts (bench/report/import_wandb.py, bench/report/wandb_results.py, bench/report/summarize_final.py), bench/report/analyze_planning_work.py, presentation materials, tests, and README | Automated tests, dry-run validation, comparison against recorded experimental results, and review of presentation claims |
| ChatGPT | Literature research assistance, technical clarification, figure preparation, and numerical consistency checks | Final report, bibliography, and figures | Cross-checked citations against original publications and measurements against experimental logs and source code |

We independently interpreted the profiling results and developed the reasoning/experimental conclusions. We take responsibility for the submitted code, methods, results, analysis, and conclusions. We reviewed and verified all AI-assisted contributions.

## 10. License and Citation

Team 28 releases this project under the [MIT License](LICENSE). The project
builds on DINO-WM by Zhou et al. (2024). The upstream code, datasets and model
checkpoints remain subject to their respective terms.

```bibtex
@misc{team282026hpml,
  title  = {Accelerating World-Model Planning with Reference-Conditioned Rollouts},
  author = {Chen, Huaiyu and Maa, Wesley and Yang, Ethan and Yu, Rebecca},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/WT-MM/hpml-wm-planning}
}
```

**Contact:** open an issue in the [team repository](https://github.com/WT-MM/hpml-wm-planning/issues).
