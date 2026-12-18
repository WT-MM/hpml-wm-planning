# Experiment tracking


`bench/import_wandb.py` imports completed evaluations without loading the model or a GPU. Pass explicit JSON files or
directories containing one supported result file each. Preview the final experiments with only the standard library.

```bash
python -S bench/import_wandb.py --dry-run --results results/mpc_final_3x200 results/spec_v2_compiled32
python -S bench/import_wandb.py --dry-run --results results/sys_2gpu_eager results/sys_2gpu_compile
python -S bench/import_wandb.py --dry-run --results results/mid2_all results/sys_unmasked_seed99
python -S bench/import_wandb.py --dry-run --results results/probe0_seed99 results/draft1
```

| Input | One run per | Measurements and comparisons |
|---|---|---|
| `specplan_eval.json` | Method across all seeds | Separate seed, episode and step tables. Recorded speedup compares pooled mean episode planning times against the first entry in `args.methods`. Both paired 95% confidence bounds are retained. |
| `multigpu.json` | GPU mode | Recorded speedup compares mean task latencies and appears on the multi-GPU run. Both modes include memory for every measured device. |
| `results.json` | Planbench variant | Task, scaling and profiler data. `derived/speedup_vs_official` uses mean latency when the official reference is present. |
| `probe_phase0.json` | Diagnostic file | Self-checks, attention kernels, timings, SVD, oracle ranks and controls. |
| `draftscan.json` | Plan | Derived speedup uses median latency against `full`. The shared scan and recall tables appear once on `full`. |

MPC history uses separate `episode_index` and `step_index` axes across seeds. Each table includes the seed and
within-seed index. The evaluator saves a flat step array without episode IDs. The importer checks that consecutive
step times sum to each episode duration and leaves the flat series intact. Candidate counts
cover full-model evaluations inside CEM. Memory fields ending in `_mb` use MiB. Evaluation files supply no training
history.

For an upload, review the source JSON for private paths and credentials first. Each run retains the original bytes
as an artifact, the file hashes and recorded settings in its config, and import-time W&B timestamps. Automatic
machine capture is disabled. After installing the SDK, use `wandb login` or set `WANDB_API_KEY`.
The upload command requires online mode. Setting `WANDB_MODE=offline` or `disabled` blocks it.
For a project that already has the eight merged systems runs, the following command adds the remaining
20 final comparison runs. For a new project, include `results/mid2_all` in the same list.

```bash
python -m pip install -r requirements-wandb.txt
python bench/import_wandb.py --entity YOUR_USER_OR_TEAM --results \
  results/mpc_final_3x200 results/spec_v2_compiled32 results/sys_2gpu_eager \
  results/sys_2gpu_compile results/sys_unmasked_seed99
```

The default project is `hpml-wm-planning`. Import serially. IDs are deterministic across moves and JSON formatting
changes. Repeating a completed import preserves the original run name and file hashes. Retry an interrupted
import with the original file bytes. If the run already has partial history, inspect it before retrying.
Use `mid2_all` or its original inputs (`mid2_seed99` and `mid2c_seed99`). The importer rejects a batch containing
the merged file and either original to avoid double counting. Separate invocations cannot detect this overlap.
Scaling-only files from `--skip-plans` and partial evaluations are unsupported. Early PlanBench files
without `meta.variant_options` cannot be checked for a missing variant.

The first test command needs only Python. The second uses the pinned W&B SDK offline with temporary files.

```bash
python -S -m unittest discover -s tests -p 'test_import_wandb.py' -v
HPML_WANDB_SDK_TEST=1 WANDB_MODE=offline python -m unittest discover -s tests -p 'test_import_wandb_sdk.py' -v
```


## Dashboard status

The team report also links this [comparison dashboard](https://forge.coreweave.com/wandb/wesley-maa-columbia-university/hpml-wm-planning/reports/Team-28-World-Model-Planning-Dashboard--VmlldzoxODQ1NDg0NA).
The checks below used the project overview and individual run pages.

Verified on December 17, 2026 (ET): the project overview displays **Public** and
87 runs. All six `historical-mpc_final_3x200-*` runs appear in the project.
Rebecca Yu is listed as the importer of the checked baseline and hybrid runs.
Both display `Finished` and `import/complete=true`.

| Run | Mean episode planning time | Success | Speedup |
|---|---:|---:|---:|
| [Full baseline](https://forge.coreweave.com/wandb/wesley-maa-columbia-university/hpml-wm-planning/runs/hist-10df50328a13d44076d0c6ede25042e3/overview) | 12.830176191525533 s | 0.48833333333333334 | 1.0 |
| [Hybrid](https://forge.coreweave.com/wandb/wesley-maa-columbia-university/hpml-wm-planning/runs/hist-cc0cad158119b88b540fb11ffbffd1e9/overview) | 2.673034565541117 s | 0.44333333333333336 | 4.79985420200814 |

Both runs report three seeds and 600 task instances. These values match the
repository's audited results. The UI identifies them as historical imports;
this integration did not upload or rerun experiments. The W&B URL redirects to
CoreWeave Forge. Project visibility was checked in the signed-in UI, not an
anonymous browser session.

The dashboard also lists retraining runs. Their presence does not establish that
those weights produced the historical final evaluation. Preserve that distinction
when obtaining missing checkpoints.
