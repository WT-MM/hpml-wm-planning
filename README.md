# HPML Final Project: Accelerating World-Model Planning with Reference-Conditioned Rollouts

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
>
> **Semester:** Fall 2026
>
> **Instructor:** Dr. Kaoutar El Maghraoui

## Team Information

**Team ID:** 28

### Roles assigned at midpoint

Harris Chen (hhc2137) - Baseline and Data

Wesley Maa (wm2505) - Predictor and Training

Ethan Yang (ey2419) - Profiling and Integration

Rebecca Yu (rjy2109) - Evaluation and Reproducibility

### Contribution summary

| Member | Contribution |
| --- | --- |
| Harris Chen | |
| Wesley Maa | |
| Ethan Yang | |
| Rebecca Yu | |

## Submission Links

| Item | Link / status |
| --- | --- |
| GitHub repository | [Team repository](https://github.com/WT-MM/hpml-wm-planning) |
| Experiment-tracking dashboard | [Team dashboard](https://wandb.ai/wesley-maa-columbia-university/hpml-wm-planning), public in the checked project settings |
| Final report | [Team Overleaf source](https://www.overleaf.com/project/6b2417c29ab61d41147ef068); final PDF export pending |
| Final presentation | [Shared team deck](https://docs.google.com/presentation/d/1Y-tB_1tvMDpa_01teVOujTH0jK8cbQRwyuP9maSm8sA/edit); final submission export pending |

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

| Study | Baseline | Measurements |
| --- | --- | --- |
| Open-loop planning | `official` | [Benchmark data](results/mid2_all/results.json) · [Phase timings](results/mid2_all/summary.md) · [Profiler output](results/mid2_seed99/profile_official.txt) |
| Closed-loop MPC | `full` | [Evaluation data](results/mpc_final_3x200/specplan_eval.json) |

*The team will add its bottleneck analysis and optimization hypotheses here.*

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
├── requirements.txt           # recorded GPU package versions; CUDA build installed separately
├── requirements-local.txt     # Mac / CPU validation dependencies
├── requirements-wandb.txt     # pinned experiment-tracking SDK
├── bench/                     # planning, training, profiling, evaluation and result exporters
├── tests/                     # numerical, aggregation and importer checks
├── tools/                     # offline results walkthrough builder
├── results/                   # historical JSON, logs, profiler output and environment snapshot
└── docs/                      # reproduction guides, generated tables, figures and earlier decks
```

Experiment settings are stored in the result JSON `args`/metadata rather than a
`configs/` directory. Final submission exports and a project-level license file
are not yet present.

| Files | Purpose |
| --- | --- |
| `bench/planbench.py`, `bench/multigpu_bench.py` | Systems optimizations, profiling and candidate splitting across GPUs |
| `bench/probe_phase0.py`, `bench/probe_math.py` | Numerical diagnostics and low-rank controls |
| `bench/collect_cem_data.py`, `bench/train_refg.py` | Training-data collection and draft training |
| `bench/specplan_models.py`, `bench/specplan_eval.py` | Draft models, online ridge and hybrid evaluation |
| `bench/mpceval.py`, `bench/mpc_utils.py` | Simulator stepping, episode splits and aggregation |
| `bench/import_wandb.py`, `bench/wandb_results.py` | Recorded-experiment validation and dashboard import |
| `bench/summarize_final.py`, `bench/final_results.py` | Comparison tables, saved-result audit and plot |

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
The historical `accelerate` version was not recorded. No minimum GPU capacity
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
python -m unittest discover -s tests -v
```

The audit checks recorded summary metrics, seed ordering, task counts, finite
values and timing totals. These commands do not rerun the simulator. The optional
W&B SDK tests are skipped unless explicitly enabled; see the
[tracking test instructions](docs/experiment_tracking.md).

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

- **Dashboard:** [public team project](https://wandb.ai/wesley-maa-columbia-university/hpml-wm-planning), which redirects to CoreWeave Forge.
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

[Numerical tests](tests/test_integrated_torch.py) · [Task outcomes](results/mpc_final_3x200/specplan_eval.json)

*The team will add its own assessment of correctness and trade-offs here.*

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude (Anthropic) | Technical clarification, implementation assistance, exploratory speculative planning, debugging, numerical validation, experiment tracking, visualization, and documentation | Benchmark scripts (bench/planbench.py, bench/draftscan.py, bench/summarize.py, bench/import_wandb.py), tests, README | GPU benchmark measurements, numerical agreement checks, simulator evaluations, and automated tests |
| OpenAI Codex | Code review, implementation assistance, debugging, W&B integration, and reproducibility documentation | Benchmark and experiment-processing scripts (bench/import_wandb.py, bench/wandb_results.py, bench/summarize_final.py), tests, and README | Automated tests, dry-run validation, and comparison against recorded experimental results |
| ChatGPT | Literature research assistance, technical clarification, figure preparation, and numerical consistency checks | Final report, bibliography, and figures | Cross-checked citations against original publications and measurements against experimental logs and source code |

We independently interpreted the profiling results and developed the reasoning/experimental conclusions. We take responsibility for the submitted code, methods, results, analysis, and conclusions. We reviewed and verified all AI-assisted contributions.

## 10. License and Citation

The upstream DINO-WM project is credited to Zhou et al. (2024) and is identified
as MIT-licensed in our integration record. This checkout has **no project-level
LICENSE file**; the team's licensing decision remains pending. Dataset and
checkpoint terms must be checked separately; the template's example MIT license
is not a license grant for this repository.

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
