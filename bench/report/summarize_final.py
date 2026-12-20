#!/usr/bin/env python3
"""Export the final PushT comparisons from recorded JSON. No model or W&B SDK is loaded."""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import fmean

if __package__:
    from . import import_wandb as inputs, wandb_results as checks
else:
    import import_wandb as inputs
    import wandb_results as checks


RESULTS = Path(__file__).resolve().parents[2] / "results"
# Each entry is a separate comparison. The two GPU panels share a CSV only.
SOURCES = (
    ("systems", "Systems ablations", "mid2_all/results.json"),
    ("unmasked", "Unmasked attention and compilation", "sys_unmasked_seed99/results.json"),
    ("multigpu", "GPU scaling, eager", "sys_2gpu_eager/multigpu.json"),
    ("multigpu", "GPU scaling, compiled", "sys_2gpu_compile/multigpu.json"),
    ("specplan32", "Compiled speculative planning", "spec_v2_compiled32/specplan_eval.json"),
    ("mpc", "Closed-loop MPC", "mpc_final_3x200/specplan_eval.json"),
)


def planbench(doc, baseline):
    inputs.validate_document(doc)
    meta, variants = doc["meta"], doc["variants"]
    n = checks.positive_int(meta["n_tasks"], "n_tasks")
    base = variants[baseline]["latency_mean_s"]
    merged = meta.get("merged")
    checks.require(bool(merged) == (baseline == "official"), "unexpected PlanBench source")
    warmup = meta["warmup_plans"]
    notes = [
        f"Baseline `{baseline}` on {n} paired open-loop validation tasks (seed {meta['seed']}). "
        f"{meta['gpu']}, PyTorch {meta['torch']}, CUDA {meta['cuda']}.",
        f"CEM uses {meta['cem_opt_steps']} iterations, {meta['batch_candidates']} candidates, "
        f"top {meta['cem_topk']}, horizon {meta['horizon']} and frameskip {meta['frameskip']}. "
        f"Timing excludes {warmup} warm-up {'plan' if warmup == 1 else 'plans'} per variant.",
    ]
    if merged:
        checks.require(set(merged["extra_variants"]) <= variants.keys(), "missing merged variants")
        extra = " and ".join(f"`{v}`" for v in merged["extra_variants"])
        notes.append(f"{extra} were timed in `{merged['extra_run']}`, a separate process on the same GPU "
                     f"and task set as `{merged['main_run']}`.")
    rows, times, startup = [], {}, []
    for name, v in variants.items():
        times[name] = checks.vector(v, "latency_s", n)
        checks.vector(v, "success", n)
        checks.vector(v, "state_dist", n)
        logs = v["eval_logs"]
        process = None
        if merged:
            process = merged["extra_run"] if name in merged["extra_variants"] else merged["main_run"]
            checks.require(v.get("from_run", merged["main_run"]) == process, f"{name}: inconsistent source run")
        first = doc.get("selfcheck", {}).get(name, {}).get("first_rollout_s")
        if first is not None and name.endswith("_compile"):
            startup.append(f"`{name}` ({first:.3f} s)")
        rows.append({
            "method": name, "baseline": baseline, "task_source": "validation", "seeds": str(meta["seed"]),
            "tasks_per_seed": n, "horizon": meta["horizon"], "candidates": meta["batch_candidates"],
            "topk": meta["cem_topk"], "cem_iterations": meta["cem_opt_steps"], "gpu": meta["gpu"],
            "process": process, "first_rollout_s": first,
            "plan_median_s": v["latency_median_s"], "plan_mean_s": v["latency_mean_s"],
            "plan_p95_s": v["latency_p95_s"], "speedup": base / v["latency_mean_s"],
            "speedup_basis": "plan_mean_s", "candidates_per_s": v["candidates_per_s"],
            "peak_alloc_mib": v["peak_mem_alloc_mb"], "success_rate": v["success_rate"],
            "mean_final_state_dist": logs["mean_state_dist"], "calculated_fields": "speedup",
        })
    if startup:
        notes.append("First-rollout times including compilation are separate from plan latency for "
                     + " and ".join(startup) + ".")
    notes.append("Speedup is calculated from the recorded means. "
                 "Throughput uses candidates per plan divided by median plan time.")
    return notes, rows, times


def multigpu(doc, compiled):
    args, devices = doc["args"], doc["devices"]
    checks.require(len(devices) == 2, "expected the two-device benchmark")
    checks.require(doc["variant"].endswith("_compile") == compiled, "unexpected GPU compilation mode")
    notes = [
        f"Open-loop PushT validation, {args['n_tasks']} paired tasks, seed {args['seed']}. "
        f"Baseline `1gpu` within `{doc['variant']}`.",
        f"CEM uses {args['opt_steps']} iterations, {args['num_samples']} candidates, top {args['topk']} "
        f"and horizon {args['goal_H']}. Peak allocation follows device order {' / '.join(devices)}, "
        "including the idle device in the one-GPU run. The benchmark reads these peaks after simulator "
        "evaluation. Only aggregate success and distance were recorded.",
        "Mean time and candidates/s are calculated. Throughput uses candidates per plan divided by "
        "median plan time. The two-GPU speedup is recorded. "
        f"Maximum absolute action difference in the self-check was "
        f"{doc['selfcheck_1gpu_vs_mgpu_max_action_diff']:.4f}.",
    ]
    rows, times = [], {}
    for plan in checks.multigpu(doc):
        cfg = plan["config"]
        name = cfg["variant"]
        v = doc[name]
        times[name] = v["latency_s"]
        rows.append({
            "method": name, "baseline": cfg["baseline"], "variant": doc["variant"],
            "task_source": "validation", "seeds": str(args["seed"]), "tasks_per_seed": args["n_tasks"],
            "horizon": args["goal_H"], "candidates": args["num_samples"], "topk": args["topk"],
            "cem_iterations": args["opt_steps"], "devices": args["devices"],
            "plan_median_s": v["latency_median_s"], "plan_mean_s": fmean(times[name]),
            "plan_p95_s": v["latency_p95_s"], "speedup": plan["summary"].get("recorded/speedup_mgpu_vs_1gpu"),
            "speedup_basis": "plan_mean_s",
            "candidates_per_s": args["num_samples"] * args["opt_steps"] / v["latency_median_s"],
            "peak_alloc_gpu0_mib": v["peak_mem_per_gpu_mb"][0], "peak_alloc_gpu1_mib": v["peak_mem_per_gpu_mb"][1],
            "success_rate": v["success_rate"], "mean_final_state_dist": v["mean_state_dist"],
            "selfcheck_max_action_diff": doc["selfcheck_1gpu_vs_mgpu_max_action_diff"],
            "calculated_fields": "plan_mean_s,candidates_per_s",
        })
    return notes, rows, times


def speculative(doc, closed_loop):
    args = doc["args"]
    # These are the two named protocols. Prevent an exploratory run from being
    # presented under a final table heading even if its internal summary is valid.
    protocol = (args["n_tasks"], checks.csv_items(args["seeds"]), args["goal_H"], args["mpc_steps"], args["early_stop"])
    expected = (200, ["99", "100", "101"], 10, 2, True) if closed_loop else (32, ["99"], 5, 1, False)
    checks.require(protocol == expected and args["task_source"] == "val+heldout"
                   and args["horizon"] == args["n_taken"] == 5, "wrong MPC protocol")
    checks.require(args["base_variant"] == "fp16_reuse_compile" and args["unmasked"] is True,
                   "expected the compiled unmasked backend")
    methods = checks.csv_items(args["methods"])
    checks.require(len(methods) == (6 if closed_loop else 7) and methods[0] == "full",
                   "wrong final comparison or baseline")
    rows, times = [], {}
    # The shared adapter validates paired seeds, raw vectors, pooled statistics
    # and the baseline declared by args.methods before any files are written.
    for cfg, _ in checks.specplan_methods(doc):
        name = cfg["variant"]
        stats, records = doc["summary"][name], doc["runs"][name]
        times[name] = [t for r in records for t in r["episode_plan_s"]]
        rows.append({
            "method": name, "baseline": cfg["baseline"], "variant": args["base_variant"],
            "unmasked": args["unmasked"], "gpu": doc["gpu"], "task_source": args["task_source"],
            "seeds": args["seeds"], "tasks_per_seed": args["n_tasks"], "episodes": stats["n_tasks_total"],
            "goal_horizon": args["goal_H"], "horizon": args["horizon"], "max_steps": args["mpc_steps"],
            "actions_per_step": args["n_taken"], "early_stop": args["early_stop"],
            "candidates": cfg["method"]["num_samples"], "topk": cfg["method"]["topk"],
            "cem_iterations": args["opt_steps"], "episode_median_s": stats["episode_median_s"],
            "episode_mean_s": stats["episode_mean_s"], "episode_p95_s": stats["episode_p95_s"],
            "step_count": sum(len(r["step_plan_s"]) for r in records),
            "step_median_s": stats["step_median_s"], "step_p95_s": stats["step_p95_s"],
            "speedup": stats["speedup_vs_base"], "speedup_basis": "episode_mean_s",
            "speedup_ci95_low": stats["speedup_ci95"][0], "speedup_ci95_high": stats["speedup_ci95"][1],
            "ci_source": "recorded", "full_evals_per_s": stats["candidates_per_s"],
            "peak_alloc_mib": stats["peak_mem_alloc_mb"], "success_rate": stats["success_rate"],
            "success_rate_seed_std": stats["success_rate_seed_std"] if len(records) > 1 else None,
            "mean_final_state_dist": stats["mean_final_state_dist"], "calculated_fields": "step_count",
        })
    first = rows[0]
    if closed_loop:
        seeds = ", ".join(checks.csv_items(args["seeds"]))
        sampling = f"{first['episodes']} paired episodes per method ({args['n_tasks']} per seed, seeds {seeds})"
        calls = f"Up to {args['mpc_steps']} planning calls per episode with early stopping on success"
    else:
        sampling = f"{first['episodes']} paired tasks per method (seed {args['seeds']})"
        calls = "One planning call per episode with early stopping disabled"
    notes = [
        f"Baseline `{first['baseline']}` on {doc['gpu']} with `{args['base_variant']}` and unmasked attention. "
        f"Sampling with replacement from `{args['task_source']}` gives {sampling}.",
        f"{calls}. Goal horizon {args['goal_H']}, planning horizon {args['horizon']}, "
        f"{args['n_taken']} actions per call and {args['opt_steps']} CEM iterations. "
        f"Timing excludes {args['warmup']} warm-up episode per method and seed.",
        "Episode time sums the planning calls in each episode. The recorded speedup intervals "
        "use 5,000 paired bootstrap samples of episodes. Throughput counts full-model evaluations "
        "inside CEM per second of planning.",
    ]
    if closed_loop:
        notes.append("Mean latency pools episodes across seeds. Memory is the maximum across seeds.")
    else:
        notes.append("In method names, `k` gives the candidate pool and `m` the verification budget. "
                     "A two-part budget switches after the first third of CEM iterations.")
    return notes, rows, times


def bootstrap_intervals(rows, times):
    """Use the original NumPy bootstrap and keep the original reported values."""
    import numpy as np
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root, for script runs
    from bench.planner.mpc_utils import paired_speedup_ci

    # summarize.py advances a single generator in variant order. The MPC
    # evaluator instead resets its generator for each paired comparison.
    rng = np.random.default_rng(0)
    for row in rows:
        if row["speedup"] is None:
            continue
        pair = times[row["baseline"]], times[row["method"]]
        if row.get("ci_source") == "recorded":
            ratio, low, high = paired_speedup_ci(*pair)
            checks.check_metric(row, "speedup_ci95_low", low)
            checks.check_metric(row, "speedup_ci95_high", high)
        else:
            ratio, low, high = paired_speedup_ci(*pair, n_boot=10000, seed=rng)
            row.update(speedup_ci95_low=low, speedup_ci95_high=high, ci_source="calculated")
            row["calculated_fields"] += ",speedup_ci95_low,speedup_ci95_high"
        checks.check_metric(row, "speedup", ratio)


def markdown_table(headers, lines):
    return ["| " + " | ".join(values) + " |"
            for values in [headers, ["---"] + ["---:"] * (len(headers) - 1), *lines]]


def render_section(slug, title, source, notes, rows):
    scope = "episode" if "episode_mean_s" in rows[0] else "plan"
    rate = "full_evals_per_s" if scope == "episode" else "candidates_per_s"
    has_ci = any(r.get("ci_source") for r in rows)
    header = ["Method", f"Median {scope} (s)", f"Mean {scope} (s)", f"P95 {scope} (s)",
              "Speedup" + (" [95% CI]" if has_ci else ""),
              "Full evals/s" if scope == "episode" else "Cand./s", "Peak (MiB)", "Success (%)", "Mean dist."]
    lines = []
    for row in rows:
        ratio = "Ref." if row["speedup"] is None else f"{row['speedup']:.3f}×"
        if row.get("ci_source"):
            ratio += f" [{row['speedup_ci95_low']:.3f}, {row['speedup_ci95_high']:.3f}]"
        peak = (f"{row['peak_alloc_gpu0_mib']:,.1f} / {row['peak_alloc_gpu1_mib']:,.1f}"
                if slug == "multigpu" else f"{row['peak_alloc_mib']:,.1f}")
        lines.append([f"`{row['method']}`", *(f"{row[scope + '_' + stat + '_s']:.3f}"
                      for stat in ("median", "mean", "p95")), ratio, f"{row[rate]:,.1f}", peak,
                      f"{100 * row['success_rate']:.2f}", f"{row['mean_final_state_dist']:.2f}"])
    if scope == "plan" and has_ci:
        notes.append("Speedup intervals are calculated with 10,000 paired task bootstrap samples.")
    section = [f"## {title}", "", *notes, "", *markdown_table(header, lines), ""]
    if slug == "mpc":
        section.extend([
            "Planning calls are counted across all seeds. Success SD is the sample standard deviation "
            "across evaluation seeds, in percentage points.", "",
            *markdown_table(["Method", "Calls", "Median per call (s)", "P95 per call (s)", "Success SD (pp)"],
                            [[f"`{r['method']}`", str(r["step_count"]), f"{r['step_median_s']:.3f}",
                              f"{r['step_p95_s']:.3f}", f"{100 * r['success_rate_seed_std']:.2f}"] for r in rows]),
            "",
        ])
    return section + [f"Source `results/{source}` · [CSV]({slug}.csv)", ""]


def build_tables(results_dir, bootstrap=False):
    """Build and validate every panel in memory before writing any output."""
    markdown = [
        "# DINO-WM planning on PushT", "",
        "**Speedup = baseline mean planning time / method mean planning time** within each panel. "
        "The median and 95th percentile (P95) describe the latency distribution. "
        "Times exclude simulation. Peak memory is allocated GPU memory. "
        "Distance is the mean final state distance to the goal. "
        "All bootstrap intervals use seed 0.", "",
    ]
    tables = {}
    for slug, title, source in SOURCES:
        try:
            doc = json.loads((results_dir / source).read_bytes(), object_pairs_hook=inputs.unique_keys)
            inputs.canonical_json(doc)  # Reject nonfinite numbers anywhere in the input.
            if slug in ("systems", "unmasked"):
                notes, rows, times = planbench(doc, "official" if slug == "systems" else "fp16_reuse")
            elif slug == "multigpu":
                notes, rows, times = multigpu(doc, "sys_2gpu_compile" in source)
            else:
                notes, rows, times = speculative(doc, slug == "mpc")
            if bootstrap:
                bootstrap_intervals(rows, times)
            markdown.extend(render_section(slug, title, source, notes, rows))
            tables.setdefault(slug, []).extend({"source": f"results/{source}", **row} for row in rows)
        except (KeyError, TypeError, ValueError, ArithmeticError) as error:
            raise ValueError(f"{source}: invalid recorded data ({error})") from error

    outputs = {"summary.md": "\n".join(markdown)}
    for slug, rows in tables.items():
        stream = io.StringIO()
        fields = dict.fromkeys(k for row in rows for k in row)
        # Keep CSV headers stable even when optional intervals are omitted.
        for key in ("speedup_ci95_low", "speedup_ci95_high", "ci_source"):
            fields.setdefault(key)
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        outputs[slug + ".csv"] = stream.getvalue()
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--out-dir", type=Path, required=True, help="destination outside results/")
    parser.add_argument("--bootstrap", action="store_true",
                        help="calculate paired plan intervals and verify recorded episode intervals with NumPy")
    args = parser.parse_args(argv)
    out = args.output_dir.expanduser().resolve()
    if RESULTS == out or RESULTS in out.parents:
        parser.error("choose an output directory outside the recorded results")
    try:
        outputs = build_tables(RESULTS, args.bootstrap)
        out.mkdir(exist_ok=True, parents=True)
        for filename in outputs:
            path = out / filename
            if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink > 1)):
                raise ValueError(f"refusing to overwrite linked or non-regular file {path}")
        for filename, data in outputs.items():
            (out / filename).write_bytes(data.encode("utf-8"))
    except ImportError:
        parser.error("--bootstrap requires NumPy from requirements.txt")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote summary.md and {len(outputs) - 1} CSV tables to {out}")


if __name__ == "__main__":
    main()
