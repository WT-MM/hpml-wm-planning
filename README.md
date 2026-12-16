# Accelerating World-Model Planning with Reference-Conditioned Rollouts

COMS 6998 High Performance Machine Learning, Fall 2026, Team 28:
Huaiyu (Harris) Chen, Wesley Maa, Ethan Yang, Rebecca Yu.

We benchmark DINO-WM planning on PushT, optimize its rollout computation, and
compare reference-conditioned draft-and-verify planning against an optimized full model.
This integration branch brings together PRs #2–#5. Historical experiment artifacts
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

- [Final results and limitations](docs/final_results.md)
- [Audited full results table](docs/generated/table.md) and [CSV](docs/generated/metrics.csv)
- [Reproduction instructions](docs/reproduction.md)
- [Integration and validation record](docs/integration.md)
- [Local final presentation](docs/HPML_Final_Presentation_Team28.pptx) and [speaker notes](docs/speaker_notes.md)
- [Offline results walkthrough](docs/results_demo.html) and [demo instructions](docs/demo.md)

![Mean episode planning time, task success and peak allocated GPU memory](docs/generated/comparison.png)

## Run local checks on a Mac

Use Python 3.12. The local requirements deliberately omit the Linux/CUDA simulator stack.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python -m unittest discover -s tests -v
python bench/final_results.py --out-dir docs/generated --plot
python tools/build_results_demo.py
```

`final_results.py` recomputes every stored summary metric from the raw arrays,
checks seed order, task counts, finite values and timing totals, and writes the
presentation data. It needs NumPy only unless `--plot` is requested. No model,
checkpoint, GPU, W&B login or network is needed for that audit.
The optional W&B SDK test is separate and skipped unless explicitly enabled.

## Code map

| Files | Purpose |
|---|---|
| `bench/planbench.py` | Official baseline, cached encodings, SDPA, precision, compilation and KV reuse variants |
| `bench/multigpu_bench.py` | Candidate splitting across GPUs |
| `bench/probe_phase0.py`, `probe_math.py` | Numerical diagnostics, low-rank probes and zero-training controls |
| `bench/mpceval.py`, `mpc_utils.py` | Simulator stepping, episode splits and aggregation |
| `bench/collect_cem_data.py`, `train_refg.py` | Training-data collection and learned draft training |
| `bench/specplan_models.py`, `specplan_eval.py` | Reference G, no-reference baseline, online ridge and hybrid evaluation |
| `bench/final_results.py` | Saved-result audit and final tables/plot |

`probe_phase0` and `specplan_eval` now share the `UnmaskedReusePredict`
implementation from `planbench`, with CPU numerical regression coverage.

## GPU reproduction

Fresh planning runs require an NVIDIA GPU, the pinned DINO-WM source, PushT data,
the released world-model checkpoint, and the team's trained draft checkpoints.
The trained draft weights and training shards are **not included in this repository**.
See [reproduction.md](docs/reproduction.md) for the exact saved final configuration,
asset checklist, a smoke run and the full evaluation command.

The recorded GPU environment is in `results/env_freeze.txt`. Installing the broad
runtime `requirements.txt` alone does not reproduce those exact versions.

## Historical experiment tracking

`bench/import_wandb.py` imports the older `planbench.py` `results.json` schema.
It does **not** accept the final `specplan_eval.json` schema. Do not rename files to
force compatibility. Its dry run needs no SDK or credentials:

```bash
python bench/import_wandb.py --results results/mid2_all --dry-run
```

To import that supported historical data, install `requirements-wandb.txt`, log in,
and run `python bench/import_wandb.py --results results/mid2_all --entity YOUR_TEAM`.
Existing runs: https://wandb.ai/wesley-maa-columbia-university/hpml-wm-planning.
This local integration does not upload or remeasure anything.

## Credits

World model, simulator and released checkpoint: [DINO-WM](https://github.com/gaoyuezhou/dino_wm),
Zhou et al. (2024), MIT license, pinned commit `0a9492fa12044b852ae9e001cc74604b79c8bb0c`.
Original branch authorship is retained in Git history. The midpoint deck's role labels
are planning assignments, not an independent record of individual contributions.
