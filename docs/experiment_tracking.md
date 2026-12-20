# Experiment tracking

The runs are on a public Weights & Biases project:
[hpml-wm-planning](https://wandb.ai/wesley-maa-columbia-university/hpml-wm-planning).
The [dashboard report](https://forge.coreweave.com/wandb/wesley-maa-columbia-university/hpml-wm-planning/reports/Team-28-World-Model-Planning-Dashboard--VmlldzoxODQ1NDg0NA)
compares the methods side by side. W&B links redirect to CoreWeave Forge.

The results were imported after the runs finished, from the JSON files in
`results/`. Imported runs are named
`historical-<folder>-<method>`, and their timestamps are import times, not run
times.

| Run | Mean episode planning time | Success |
| --- | ---: | ---: |
| [Full planner](https://forge.coreweave.com/wandb/wesley-maa-columbia-university/hpml-wm-planning/runs/hist-10df50328a13d44076d0c6ede25042e3/overview) | 12.83 s | 48.8% |
| [Hybrid](https://forge.coreweave.com/wandb/wesley-maa-columbia-university/hpml-wm-planning/runs/hist-cc0cad158119b88b540fb11ffbffd1e9/overview) | 2.67 s | 44.3% |

## Importer

`bench/report/import_wandb.py` reads finished result files and needs neither the model
nor a GPU. Pass JSON files, or folders that hold one result file each.
`--dry-run` validates the inputs with only the standard library.

```bash
python -S bench/report/import_wandb.py --dry-run --results results/mpc_final_3x200 results/spec_v2_compiled32
python -S bench/report/import_wandb.py --dry-run --results results/sys_2gpu_eager results/sys_2gpu_compile
python -S bench/report/import_wandb.py --dry-run --results results/mid2_all results/sys_unmasked_seed99
python -S bench/report/import_wandb.py --dry-run --results results/probe0_seed99 results/draft1
```

| Input file | One run per | What is logged |
| --- | --- | --- |
| `specplan_eval.json` | Method, across all seeds | Seed, episode and step tables. Speedup compares pooled mean episode planning time with the first method in `args.methods`, with the paired 95% interval. |
| `multigpu.json` | GPU mode | Speedup from mean task latency, and memory for every device. |
| `results.json` | Planbench variant | Task, scaling and profiler data. `derived/speedup_vs_official` uses mean latency. |
| `probe_phase0.json` | File | Self-checks, attention kernels, timings, SVD, oracle ranks and controls. |
| `draftscan.json` | Plan | Speedup from median latency against `full`. The scan and recall tables are logged once, on `full`. |

Memory fields ending in `_mb` are in MiB. The closed-loop files store step
times as one flat array; the importer checks that consecutive step times add up
to each episode's time.

## Uploading

```bash
python -m pip install -r requirements-wandb.txt
wandb login
python bench/report/import_wandb.py --entity YOUR_USER_OR_TEAM --results \
  results/mid2_all results/mpc_final_3x200 results/spec_v2_compiled32 \
  results/sys_2gpu_eager results/sys_2gpu_compile results/sys_unmasked_seed99
```

The default project is `hpml-wm-planning`. Run IDs are deterministic, so
repeating an import does not add duplicate runs. Each run keeps the source JSON as an artifact.

`mid2_all` is a merge of `mid2_seed99` and `mid2c_seed99`. The importer refuses
a batch that contains the merged file together with either source, to avoid
counting the same plans twice. Import one or the other.

## Tests

The first command needs only Python. The second uses the pinned W&B SDK in
offline mode.

```bash
python -S -m unittest discover -s tests -p 'test_import_wandb.py' -v
HPML_WANDB_SDK_TEST=1 WANDB_MODE=offline python -m unittest discover -s tests -p 'test_import_wandb_sdk.py' -v
```
