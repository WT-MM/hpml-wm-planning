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

- **Harris Chen:** I added the planning-work analysis (`tools/analyze_planning_work.py`) and validation checks comparing full CEM’s 9,000 full-model evaluations per plan with hybrid’s 1,830. I also prepared and revised the final presentation and speaker notes, and helped clarify the project’s results and submission documentation.
- **Wesley Maa:** I built the benchmark harness and the systems optimizations (`bench/planbench.py`, `bench/multigpu_bench.py`): observation caching, fused attention, reduced precision, key-value reuse, unmasked frame-wise attention, compilation, and the two-GPU candidate split, with the profiling and numerical-agreement checks. I designed and implemented the reference draft, online ridge, and hybrid planners (`bench/specplan_models.py`, `bench/specplan_eval.py`), collected the training data and trained the draft models (`bench/collect_cem_data.py`, `bench/train_refg.py`), and ran the single-plan and 600-episode closed-loop evaluations. My work focused on the profiling, optimization, and measurement portions of the performance workflow.
- **Ethan Yang:** I integrated the team’s benchmark and evaluation code and added a script to validate the recorded experimental results (`bench/final_results.py`). I also added numerical consistency tests, organized the README, and updated the reproduction instructions (`docs/reproduction.md`). My work focused on the integration, validation, and reproducibility portions of the performance workflow.
- **Rebecca Yu:** I extended the W&B importer to log our final experiments (`bench/import_wandb.py`, `bench/wandb_results.py`) and built the W&B dashboard to visualize and compare results. I wrote a script to validate and reproduce our results tables (`bench/summarize_final.py`), added tests, updated the reproduction instructions, and drafted the final report. My work focused on the re-measurement, validation, and explaining the results portions of the performance workflow.

## Submission Links

| Item | Link / status |
| --- | --- |
| GitHub repository | [Team repository](https://github.com/WT-MM/hpml-wm-planning) |
| Experiment-tracking dashboard | [Team dashboard](https://wandb.ai/wesley-maa-columbia-university/hpml-wm-planning) |
| Final report | [Report PDF](deliverables/Team28_HPML_Final_Report.pdf) |
| Final presentation | [Slides PDF](deliverables/Team28_HPML_Final_Presentation.pdf) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

The [14-slide PowerPoint](docs/HPML_Final_Presentation_Team28.pptx) and its
[presentation guide](docs/presentation_guide.md) are earlier versions retained
for reference. Their narration and 10-minute timing plan do not describe the
submitted 23-slide presentation PDF.

## 1. Problem Statement

We investigate how to reduce planning latency in DINO-WM while maintaining task
success on the PushT manipulation benchmark. At inference time, the cross-entropy
method (CEM) in the baseline planner evaluates 300 candidate action sequences in
each of 30 iterations, requiring 9,000 full-model rollouts per plan. These repeated
predictions limit how often the agent can replan. We aim to speed up each rollout
and use a lightweight model to screen candidates before full-model evaluation.

## 2. Model and Setup

- **Model:** DINO-WM PushT checkpoint `model_latest.pth`, DINOv2 `dinov2_vits14`
  encoder, ViT predictor with 6 layers and 16 heads, and context of 3 frames ×
  196 tokens. The learned draft predicts low-rank residuals around a reference rollout.
- **Framework:** recorded Python 3.12.15, PyTorch 2.15.0+cu132 and CUDA 13.2;
  see the [environment snapshot](results/env_freeze.txt).
- **Dataset:** released PushT `pusht_noise.zip` from [DINO-WM's OSF assets](https://osf.io/bmw48/).
  The final evaluation samples 200 task instances per seed from validation episodes
  and the last 500 training episodes reserved from draft training. The dataset is
  external; its total size and dataset-specific license are not recorded here and
  must be checked with the upstream release before redistribution.
- **Upstream changes:** external [DINO-WM](https://github.com/gaoyuezhou/dino_wm)
  is pinned to `0a9492fa12044b852ae9e001cc74604b79c8bb0c`.
  This repository supplies runtime patches, benchmark harnesses, draft models and
  evaluation tools; it does not edit the external source checkout.
- **Hardware:** one NVIDIA GeForce RTX 5090 for the headline result. The systems
  benchmark records an AMD Ryzen 9 9950X CPU and driver 580.142; separate two-GPU
  experiments are reported in their own panels.

Model and hardware details: [recorded systems setup](results/mid2_all/summary.md).
Final configuration: [raw evaluation](results/mpc_final_3x200/specplan_eval.json).

## 3. Baseline, Bottleneck and Optimizations

**Open-loop baseline.** On one RTX 5090, the released DINO-WM planner
(`official`) evaluated 300 candidates per CEM iteration for 30 iterations.
It averaged **71.35 s per plan**, peaked at **18.1 GiB** of allocated GPU memory
and solved all [16 PushT validation tasks](results/mid2_all/results.json).

**Bottleneck.** The [phase timings](results/mid2_all/summary.md) show that
candidate rollouts in the predictor took **95.5%** of planning time. Observation
encoding took 4.3% and all other steps together took 0.2%. In a separate
[PyTorch Profiler run](results/mid2_seed99/profile_official.txt), matrix
multiplications in linear layers and attention accounted for 59% of GPU time
among the top recorded kernels.

The table pairs the design goals in Sections III–IV of the
[team report](deliverables/Team28_HPML_Final_Report.pdf) with
the [measured results](docs/final_tables/systems.csv). All speedups compare
mean time per plan with `official` and exclude one-time compilation.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| All candidates share the starting observation. | Cache its embeddings once per plan. | Eliminate repeated encoding for a small time saving. | 68.26 s (1.05×) |
| Materializing attention scores consumes GPU memory. | Add fused scaled dot-product attention (SDPA) to caching. | Reduce memory traffic and peak allocation. | 39.99 s (1.78×), 5.1 GiB peak |
| Matrix multiplications dominate GPU kernel time. | Run the cached SDPA planner with TF32 or FP16. | Speed up matrix multiplications on Tensor Cores. | TF32 27.72 s (2.57×), FP16 14.27 s (5.00×) |
| Earlier frames stay unchanged as the context grows. | Reuse attention keys and values in the FP16 planner. | Compute only new tokens during context growth. | 10.09 s (7.07×), 9.2 GiB peak |
| Fixed input shapes allow operator fusion. | Apply `torch.compile` to the FP16 planner with reuse. | Reduce steady-state rollout time. | **9.31 s (7.66×)**, 16/16 tasks solved |

**Closed-loop MPC.** The [midpoint goal](docs/midpoint_report_text.md#project-summary)
was **at least a 1.5× speedup at unchanged task success** against the optimized full
planner (`full`). The hybrid planner uses a reference-conditioned model with
online corrections to screen candidates, then runs DINO-WM on a shortlist.
Across [600 paired episodes](results/mpc_final_3x200/specplan_eval.json), mean
planning time per episode fell from **12.83 s to 2.67 s (4.80×)**. The hybrid
planner exceeded the speed target, but success fell from 48.8% to 44.3%.

## 4. Results Summary

Final closed-loop MPC comparison: `full` versus `hybrid:k1000:m90-45`.

| Metric | Baseline | Optimized | Change | Source |
| --- | ---: | ---: | --- | --- |
| Task success | 48.8% (293/600) | 44.3% (266/600) | −4.5 percentage points | [Raw results](results/mpc_final_3x200/specplan_eval.json) |
| Mean episode planning time | 12.830 s | 2.673 s | 4.80× speedup, paired 95% CI 4.73–4.87 | [Raw results](results/mpc_final_3x200/specplan_eval.json) |
| Median episode planning time | 16.160 s | 3.303 s | Lower median latency | [Raw results](results/mpc_final_3x200/specplan_eval.json) |
| Peak allocated GPU memory | 8.83 GiB | 2.70 GiB | Lower peak allocation | [Raw results](results/mpc_final_3x200/specplan_eval.json) |

**Measurement method:** seeds 99, 100 and 101, with 200 sampled task instances per
seed and method. One warm-up episode per seed and method is excluded. GPU timers
synchronize around each planning call; episode planning time sums up to two calls
and excludes simulator execution, loading and goal encoding. Speedup divides
pooled mean episode times. The paired bootstrap uses 5,000 resamples and seed 0.
Memory is peak PyTorch allocation, not total device usage.

[Recorded results for all methods](docs/final_tables/summary.md)

## 5. Repository Structure

```text
.
├── README.md
├── LICENSE                    # MIT license
├── deliverables/              # final report and presentation PDFs
├── requirements.txt           # recorded GPU package versions; CUDA build installed separately
├── requirements-local.txt     # Mac / CPU validation dependencies
├── requirements-wandb.txt     # pinned experiment-tracking SDK
├── bench/                     # planning, training, profiling, evaluation and result exporters
├── tests/                     # numerical, aggregation and importer checks
├── tools/                     # workload analysis and offline results-demo builder
├── results/                   # historical JSON, logs, profiler output and environment snapshot
└── docs/                      # reproduction guides, tables, figures, PowerPoint and presentation guide
```

The result JSON files store experiment settings in their `args` and metadata fields.

| Files | Purpose |
| --- | --- |
| `bench/planbench.py`, `bench/multigpu_bench.py` | Systems optimizations, profiling and candidate splitting across GPUs |
| `bench/probe_phase0.py`, `bench/probe_math.py` | Numerical diagnostics and low-rank controls |
| `bench/collect_cem_data.py`, `bench/train_refg.py` | Training-data collection and draft training |
| `bench/specplan_models.py`, `bench/specplan_eval.py` | Draft models, online ridge and hybrid evaluation |
| `bench/mpceval.py`, `bench/mpc_utils.py` | Simulator stepping, episode splits and aggregation |
| `bench/import_wandb.py`, `bench/wandb_results.py` | Recorded-experiment validation and dashboard import |
| `bench/summarize_final.py`, `bench/final_results.py` | Comparison tables, saved-result audit and plot |

### Course Repository Structure Mapping

Our repository organizes the required components as follows:

| Required directory | Equivalent location | Contents |
| --- | --- | --- |
| `configs/` | `results/`, upstream DINO-WM `conf/` | Recorded experiment configurations, hyperparameters, seeds, and model settings |
| `scripts/` | `bench/`, `tools/` | Training, benchmarking, profiling, evaluation, experiment tracking, and visualization scripts |
| `src/` | `bench/` | Planning optimizations, draft models, numerical methods, and evaluation utilities |

We retain the existing directory structure to preserve compatibility
with the documented reproduction commands.

## 6. How to Reproduce

### 6.1 Environment

For saved-result analysis and local checks on a Mac, use Python 3.12:

```bash
git clone https://github.com/WT-MM/hpml-wm-planning.git
cd hpml-wm-planning
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
```

Fresh GPU experiments require Linux, an NVIDIA CUDA GPU and the recorded software
stack in Section 2. Install the matching CUDA PyTorch build and `requirements.txt`
using the [GPU setup guide](docs/systems_benchmarks.md#rerun-the-gpu-benchmarks).
The historical `accelerate` version was not recorded; the requirements file uses
the upstream compatibility pin, `accelerate==0.26.1`, rather than a verified
historical version. No minimum GPU capacity
has been validated independently of the measured RTX 5090 setup.

### 6.2 Data

Download the upstream `datasets/pusht_noise.zip` and `checkpoints/outputs.zip`
from [OSF](https://osf.io/bmw48/). Extract them outside the checkout into
`$HPML_W/data/pusht_noise/` and `$HPML_W/ckpt/outputs/pusht/`, respectively.
The [asset checklist](docs/reproduction.md#fresh-nvidia-gpu-evaluation) specifies
the upstream commit, DINOv2 cache and environment variables. Data and weights
are not committed; there is no `download_dataset.sh` in this repository.

### 6.3 Baseline and Optimized Runs

The [complete GPU command](docs/reproduction.md#fresh-nvidia-gpu-evaluation)
runs the baseline and all five alternatives in the same evaluation, with the
recorded seeds, task counts and CEM settings. Use a separate output directory
for fresh runs. The [systems reproduction commands](docs/systems_benchmarks.md#rerun-the-gpu-benchmarks)
rerun the earlier official baseline and systems ablations.

**Checkpoint limitation:** the original Ref G and NoRef G weights used for the
historical evaluation are absent. The report identifies later retraining artifacts,
but their hashes and contents have not been verified here; results from those
weights must be labeled as a new experiment. See the asset checklist before
attempting GPU reproduction.

### 6.4 Evaluation

`bench/specplan_eval.py` performs simulator evaluation as part of the full GPU
command above. To audit the saved per-task arrays and regenerate the metrics locally:

```bash
python bench/final_results.py --out-dir /tmp/hpml-final-audit --plot
python tools/analyze_planning_work.py
python -m unittest discover -s tests -v
```

The audit checks recorded summary metrics, seed ordering, task counts, finite
values and timing totals. These commands do not rerun the simulator. The optional
W&B SDK tests are skipped unless explicitly enabled; see the
[tracking test instructions](docs/experiment_tracking.md).

To reproduce the presentation’s workload comparison, `analyze_planning_work.py`
checks 18 saved counters across methods and seeds and runs seven synthetic CPU
cases. It writes [the workload analysis](docs/generated/planning_work.json).
Full CEM evaluates 9,000 candidates per plan with DINO-WM. The hybrid planner
evaluates 1,830 (79.7% fewer). These counts include reference candidates and
exclude the final check of the mean plan.

### 6.5 Profiling

The [systems reproduction commands](docs/systems_benchmarks.md#rerun-the-gpu-benchmarks)
pass `--profile --phase-tasks 1` to `bench/planbench.py` and save
`profile_<variant>.txt` tables. The saved
[official profiler table](results/mid2_seed99/profile_official.txt) and
[phase/scaling summary](results/mid2_all/summary.md) can be inspected without a GPU.
These outputs are text tables, not Perfetto traces.

### 6.6 Quickstart: Headline Result

From the repository root, regenerate the headline table from the recorded results
with Python 3.9+ and only the standard library:

```bash
python3 -S bench/summarize_final.py --output-dir /tmp/hpml-tables
```

Read `/tmp/hpml-tables/summary.md`, under **Closed-loop MPC**, for the baseline
and hybrid comparison in Section 4. This needs no GPU, checkpoint, login or
network; it reproduces the table from saved measurements, not GPU execution.
Add `--bootstrap` in the local environment to recompute the confidence intervals.
A fresh full-run duration has not been validated in this integration.

## 7. Experiment Tracking

- **Dashboard:** [public team project](https://wandb.ai/wesley-maa-columbia-university/hpml-wm-planning)
- **Platform:** Weights & Biases / CoreWeave Forge.
- **Baseline and optimized identifiers:** `historical-mpc_final_3x200-*` runs;
  the compared methods are `full` and `hybrid:k1000:m90-45`. Do not rely on unverified baseline/optimized tags.
- **Comparison view:** [Team 28 dashboard report](https://forge.coreweave.com/wandb/wesley-maa-columbia-university/hpml-wm-planning/reports/Team-28-World-Model-Planning-Dashboard--VmlldzoxODQ1NDg0NA).
- **Run verification:** [baseline and hybrid run links and metrics](docs/experiment_tracking.md#dashboard-status).
  They were checked as finished historical imports with `import/complete=true`.
  Project settings showed Public; anonymous access was not separately tested.

Validate the six final comparison inputs without credentials, an SDK or a GPU:

```bash
python3 -S bench/import_wandb.py --dry-run --results \
  results/mid2_all results/mpc_final_3x200 results/spec_v2_compiled32 \
  results/sys_2gpu_eager results/sys_2gpu_compile results/sys_unmasked_seed99
```

The [tracking guide](docs/experiment_tracking.md) covers five supported result
formats, units, duplicate detection and upload commands. Dashboard import times
are not experiment execution times.

## 8. Correctness, Trade-offs and Observations

**Candidate agreement.** We compared the released planner and optimized variants
on one PushT task with the same 300 candidate action sequences. The
[benchmark check](bench/planbench.py#L415) requires the FP32 `cache` and
`cache_sdpa` variants to retain at least 15 of the baseline's 30 elite candidates.
In this [rollout check](results/mid2_all/results.json), every tested variant
retained all 30 and selected the same best candidate. With compiled FP16 and
key-value reuse, the maximum absolute difference in objective value was 0.00394
across candidates, compared with a baseline objective range of 1.37.

**Observations from the [team report](deliverables/Team28_HPML_Final_Report.pdf)
(Sections IV–V)**

- **Observation caching.** Encoding the initial observation once per plan gave a
  1.05× speedup. Encoding accounted for only 4.3% of the
  [baseline planning time](results/mid2_all/summary.md).
- **Key-value reuse.** Keeping earlier keys and values in GPU memory reduced
  [mean FP16 planning time](docs/final_tables/systems.csv) from 14.27 to 10.09 s
  per plan. Peak allocation rose from 3.7 to 9.2 GiB.
- **Full-plan accuracy.** The released planner and compiled FP16 reuse variant
  both solved all 16 [open-loop tasks](docs/final_tables/systems.csv), but mean
  final distance to the goal increased from 25.54 to 29.13. Agreement on one
  candidate batch did not guarantee identical trajectories across CEM iterations.
- **Closed-loop planning.** Across [600 paired episodes](results/mpc_final_3x200/specplan_eval.json),
  the hybrid planner reduced mean planning time from 12.83 to 2.67 s per episode.
  It solved 17 episodes the optimized full planner missed and missed 44 that the
  full planner solved. Success fell from 48.8% to 44.3%. Full-model verification
  can only evaluate candidates that survive screening.

![Open-loop benchmark on 16 PushT tasks comparing median planning time, speedup, peak GPU memory and tasks solved](results/mid2_all/summary.png)

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude (Anthropic) | Technical clarification, implementation assistance, exploratory speculative planning, debugging, numerical validation, experiment tracking, visualization, and documentation | Benchmark scripts (bench/planbench.py, bench/draftscan.py, bench/summarize.py, bench/import_wandb.py), tests, README | GPU benchmark measurements, numerical agreement checks, simulator evaluations, and automated tests |
| OpenAI Codex | Code review, implementation assistance, debugging, W&B integration, planning-work analysis, presentation preparation, and reproducibility documentation | Benchmark and experiment-processing scripts (bench/import_wandb.py, bench/wandb_results.py, bench/summarize_final.py), tools/analyze_planning_work.py, presentation materials, tests, and README | Automated tests, dry-run validation, comparison against recorded experimental results, and review of presentation claims |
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
