# Results

These folders hold the output of the GPU runs exactly as the benchmark scripts
wrote them. Each folder keeps the name of the run that produced it, because the
dashboard run names and the tests use those names.

All runs used PushT, CEM with 30 iterations at horizon 5, and RTX 5090s. The
seed is 99 unless noted. `env_freeze.txt` is the `pip freeze` of the environment.

## Systems optimizations

Open-loop plans on 16 paired tasks, written by `bench/systems/planbench.py` and
`bench/systems/multigpu_bench.py`.

| Folder | Contents | Used in |
| --- | --- | --- |
| `mid2_all/` | The eight single-GPU variants, from the released planner to compiled FP16 with key-value reuse. Merged from the two folders below with `bench/systems/merge_runs.py`. | Report Table II, first panel |
| `mid2_seed99/` | Six variants, the profiler tables and the cost-against-candidates scan. | Source for `mid2_all` |
| `mid2c_seed99/` | The two compiled variants, run as a second process on the same GPU. | Source for `mid2_all` |
| `sys_unmasked_seed99/` | Unmasked frame-wise attention, with and without compilation. | Report Table II, second panel |
| `sys_2gpu_eager/`, `sys_2gpu_compile/` | Candidates split across two GPUs. | Two-GPU comparison |
| `mid_seed99/` | The first run, with four variants. `mid2_all` replaces it. | Earlier run |
| `smoke/` | A two-task run that checks the pipeline end to end. | Importer tests |

## Diagnostics

| Folder | Contents | Used in |
| --- | --- | --- |
| `probe0_seed99/` | Numerical checks and the SVD of rollout features around a reference, on 8 tasks (`bench/probes/probe_phase0.py`). | Low-rank result in the report |
| `draft1/` | An early scan of how well cheaper drafts find the elite candidates (`bench/probes/draftscan.py`). | Exploration only |

## Draft planners

Written by `bench/planner/specplan_eval.py`. The method names in these files map to the
report as follows.

| Name in the files | Name in the report |
| --- | --- |
| `full` | Full planner (optimized, 300 candidates) |
| `few150` | Fewer candidates (150) |
| `online:k1000:m60` | Online ridge |
| `norefg:m60` | No-reference draft |
| `refg:m60` | Reference draft |
| `hybrid:k1000:m90-45` | Hybrid |

`k` is the number of candidates the draft scores and `m` is the number the full
model then verifies. `m90-45` verifies 90 in the first ten iterations and 45
after that.

| Folder | Contents | Used in |
| --- | --- | --- |
| `mpc_final_3x200/` | Closed-loop evaluation: 200 episodes for each of seeds 99, 100 and 101, up to two planning calls per episode. | Report Table IV |
| `spec_v2_compiled32/` | Single plans on 32 tasks with the compiled full model. | Report Table III |
| `spec_mpc_official16/` | A 16-episode closed-loop pilot run before the final evaluation, with the first draft checkpoints. | Not reported |
| `spec_h5_v2_32/` | Single plans on 32 tasks comparing verification budgets, without compilation. | `figures/` |
| `spec_h5_all32_clean/` | The same comparison with the first draft checkpoints. | `figures/` |
| `spec_rank_ablation32/` | Single plans on 32 tasks with a draft trained with the ranking loss added (`--rank-weight`). | Not reported |

`figures/` holds the plots that `bench/report/plot_specplan.py` draws from these files.

The summary tables built from these folders are in
[`docs/tables/summary.md`](../docs/tables/summary.md). The audit of
the closed-loop file and the count of full-model evaluations per plan are in
`docs/audit/`.
