# Accelerating World-Model Planning with Reference-Conditioned Rollouts

COMS 6998 High Performance Machine Learning, Fall 2026, Team 28:
Huaiyu (Harris) Chen, Wesley Maa, Ethan Yang, Rebecca Yu.

We benchmark DINO-WM planning on PushT, optimize its rollout computation, and
compare reference-conditioned draft-and-verify planning against an optimized full model.
This integration brings together the implementation merged in PR #7, the final
validation and presentation work in PR #6, and Rebecca Yu's tracking and table
exports from PR #8. Historical experiment artifacts
remain unchanged. The local validation checks code and saved results, not a new GPU run.

## Final result

On the saved **3 seeds × 200 sampled tasks** closed-loop evaluation, the hybrid
planner takes **2.673 s mean episode planning time**, versus **12.830 s** for the
compiled full planner: **4.80× speedup** (paired bootstrap 95% CI 4.73–4.87).
Its success rate is **44.3% (266/600)** versus **48.8% (293/600)**, a **4.5 percentage-point decrease**.
Peak allocated GPU memory is **2.70 GiB**, versus **8.83 GiB**.
These measurements show a speed/quality tradeoff, not unchanged task success.

The original systems-only benchmark and the final learned-planner evaluation use
**different tasks and protocols**. Do not turn their latency ratio into a paired
end-to-end speedup claim. The original 16-task result is preserved in
[the midpoint summary](results/mid2_all/summary.md).

- [All six experiment panels](docs/final_tables/summary.md) and [systems benchmarks](docs/systems_benchmarks.md)
- [Experiment tracking and upload instructions](docs/experiment_tracking.md)
- [Final results and limitations](docs/final_results.md)
- [Audited full results table](docs/generated/table.md) and [CSV](docs/generated/metrics.csv)
- [Reproduction instructions](docs/reproduction.md)
- [Integration and validation record](docs/integration.md)
- [Submission checklist](docs/submission_checklist.md) and [integration AI-use record](docs/ai_use_integration.md)
- [Final presentation](docs/HPML_Final_Presentation_Team28.pptx) and [presentation guide](docs/presentation_guide.md) — 14 slides, with target times totaling 10:00 and narration in the PowerPoint notes.
- [Offline results walkthrough](docs/results_demo.html) and [demo instructions](docs/demo.md)

![Mean episode planning time, task success and peak allocated GPU memory](docs/generated/comparison.png)

## Quickstart with recorded results

From the repository root, Python 3.9+ can validate the recorded results and export
all comparison tables using only the standard library:

```bash
python3 -S bench/summarize_final.py --output-dir /tmp/hpml-tables
```

This retains recorded confidence intervals. The NumPy command below also
recalculates and checks the bootstrap intervals. Neither command runs a new
experiment.

## Run local checks on a Mac

Use Python 3.12. The local requirements deliberately omit the Linux/CUDA simulator stack.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python -m unittest discover -s tests -v
python bench/summarize_final.py --output-dir docs/final_tables --bootstrap
python bench/final_results.py --out-dir docs/generated --plot
python tools/analyze_planning_work.py
python tools/build_results_demo.py
```

`summarize_final.py` exports six experiment panels to five CSVs, keeping each
protocol and baseline separate. `final_results.py` recomputes every stored summary metric from the raw arrays,
checks seed order, task counts, finite values and timing totals, and writes the
presentation data. It needs NumPy only unless `--plot` is requested. No model,
checkpoint, GPU, W&B login or network is needed for that audit.
The optional W&B SDK test is separate and skipped unless explicitly enabled.

`analyze_planning_work.py` reproduces the presentation's candidate-work chart:
9,000 full-model evaluations per plan for full CEM versus 1,830 for hybrid
(79.7% fewer). It checks 18 saved method/seed counters and seven tiny synthetic
CPU planner cases, writing [the analysis JSON](docs/generated/planning_work.json).
Counts include CEM references and exclude the final mean-plan diagnostic.
The CPU cases check accounting, not GPU speed or PushT quality.

## Code map

| Files | Purpose |
|---|---|
| `bench/planbench.py` | Official baseline, cached encodings, SDPA, precision, compilation and KV reuse variants |
| `bench/multigpu_bench.py` | Candidate splitting across GPUs |
| `bench/probe_phase0.py`, `probe_math.py` | Numerical diagnostics, low-rank probes and zero-training controls |
| `bench/mpceval.py`, `mpc_utils.py` | Simulator stepping, episode splits and aggregation |
| `bench/collect_cem_data.py`, `train_refg.py` | Training-data collection and learned draft training |
| `bench/specplan_models.py`, `specplan_eval.py` | Reference G, no-reference baseline, online ridge and hybrid evaluation |
| `bench/import_wandb.py`, `wandb_results.py` | Validate five result formats and import recorded experiments into W&B |
| `bench/summarize_final.py` | Export systems, GPU scaling, speculative planning and MPC comparison tables |
| `bench/final_results.py` | Saved-result audit and final tables/plot |

`probe_phase0` and `specplan_eval` now share the `UnmaskedReusePredict`
implementation from `planbench`, with CPU numerical regression coverage.

## GPU reproduction

Fresh planning runs require an NVIDIA GPU, the pinned DINO-WM source, PushT data,
the released world-model checkpoint, and the team's trained draft checkpoints.
The trained draft weights and training shards are **not included in this repository**.
See [reproduction.md](docs/reproduction.md) for the exact saved final configuration,
asset checklist, a smoke run and the full evaluation command.

The recorded GPU environment is in `results/env_freeze.txt`. `requirements.txt`
pins the recorded package versions where available; install the matching CUDA
build separately. The historical `accelerate` version was not recorded. Use
`requirements-local.txt` for Mac checks.

## Experiment tracking

The importer supports PlanBench, SpecPlan/MPC, multi-GPU, phase-zero diagnostics,
and draft-scan results. Validate the six final comparison inputs without an SDK,
credentials, network access, or GPU:

```bash
python -S bench/import_wandb.py --dry-run --results \
  results/mid2_all results/mpc_final_3x200 results/spec_v2_compiled32 \
  results/sys_2gpu_eager results/sys_2gpu_compile results/sys_unmasked_seed99
```

See [tracking instructions](docs/experiment_tracking.md) for supported schemas,
units, duplicate detection, SDK tests, and upload commands. The
[team dashboard](https://wandb.ai/wesley-maa-columbia-university/hpml-wm-planning)
is public and includes all six final MPC methods. The full and hybrid runs were
verified as finished with `import/complete=true`; see the
[dashboard verification](docs/experiment_tracking.md#dashboard-status).
Import timestamps are not experiment execution timestamps.

## Credits

World model, simulator and released checkpoint: [DINO-WM](https://github.com/gaoyuezhou/dino_wm),
Zhou et al. (2024), MIT license, pinned commit `0a9492fa12044b852ae9e001cc74604b79c8bb0c`.
Original branch authorship is retained in Git history. The midpoint deck's role labels
are planning assignments, not an independent record of individual contributions.
