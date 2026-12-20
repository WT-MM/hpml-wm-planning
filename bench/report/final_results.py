#!/usr/bin/env python3
"""Audit saved final MPC results and produce reviewable tables without a GPU.

Never changes the measured JSON. Pairing is checked by seed and array position;
the historical file has no episode/offset IDs, so identity cannot be proven here.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.planner.mpc_utils import aggregate_mpc_results

DEFAULT_SOURCE = ROOT / "results/mpc_final_3x200/specplan_eval.json"
LABELS = {
    "full": "Full (300)", "few150": "Full (150)",
    "online:k1000:m60": "Online ridge", "norefg:m60": "No reference",
    "refg:m60": "Reference G", "hybrid:k1000:m90-45": "Hybrid",
}


def audit_results(data):
    runs, args = data["runs"], data["args"]
    if not runs or "full" not in runs:
        raise ValueError("Missing full baseline")
    expected_seeds = [int(s) for s in args["seeds"].split(",")]
    n = int(args["n_tasks"])
    for name, seed_runs in runs.items():
        seeds = [r["seed"] for r in seed_runs]
        if seeds != expected_seeds or len(set(seeds)) != len(seeds):
            raise ValueError(f"{name}: seed order/count differs from declared pairing")
        for r in seed_runs:
            for field in ("episode_plan_s", "success", "final_state_dist", "final_obj"):
                if len(r[field]) != n:
                    raise ValueError(f"{name}: {field} length differs from n_tasks")
                if not np.isfinite(np.asarray(r[field], dtype=float)).all():
                    raise ValueError(f"{name}: non-finite {field}")
            if any(type(v) is not bool for v in r["success"]):
                raise ValueError(f"{name}: success entries must be booleans")
            ep = np.asarray(r["episode_plan_s"], dtype=float)
            steps = np.asarray(r["step_plan_s"], dtype=float)
            if not n <= len(steps) <= n * int(args["mpc_steps"]):
                raise ValueError(f"{name}: invalid step count")
            if not np.isfinite(steps).all() or (steps <= 0).any() or (ep <= 0).any():
                raise ValueError(f"{name}: latency must be finite and positive")
            if not np.isclose(ep.sum(), steps.sum(), rtol=1e-10, atol=1e-8):
                raise ValueError(f"{name}: episode and step time totals disagree")
            mem = r["peak_mem_alloc_mb"]
            if not np.isfinite(mem) or mem < 0:
                raise ValueError(f"{name}: invalid memory")

    summary = aggregate_mpc_results(runs, base_name="full")
    stored = data["summary"]
    if set(stored) != set(summary):
        raise ValueError("Stored summary method set differs from raw runs")
    for name, metrics in summary.items():
        for key, value in metrics.items():
            if key not in stored[name] or not np.allclose(value, stored[name][key], rtol=1e-8, atol=1e-10):
                raise ValueError(f"Stored summary mismatch: {name}.{key}")

    baseline = np.concatenate([r["success"] for r in runs["full"]])
    details = {}
    for name, seed_runs in runs.items():
        success = np.concatenate([r["success"] for r in seed_runs])
        details[name] = {
            "success_count": int(success.sum()),
            "success_delta_pp": float(100 * (success.mean() - baseline.mean())),
            "wins_vs_full": int((success & ~baseline).sum()),
            "losses_vs_full": int((~success & baseline).sum()),
            "seed_success_counts": [int(sum(r["success"])) for r in seed_runs],
        }
    return summary, details


def markdown_table(summary, details):
    lines = [
        "| Method | Episode mean / median (s) | Step median / p95 (s) | Speedup [95% CI] | Peak allocated GiB | Success | State distance |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in summary.items():
        lo, hi = m["speedup_ci95"]
        lines.append(
            f"| `{name}` | {m['episode_mean_s']:.3f} / {m['episode_median_s']:.3f} "
            f"| {m['step_median_s']:.3f} / {m['step_p95_s']:.3f} "
            f"| {m['speedup_vs_base']:.2f}× [{lo:.2f}, {hi:.2f}] "
            f"| {m['peak_mem_alloc_mb']/1024:.2f} "
            f"| {100*m['success_rate']:.1f}% ({details[name]['success_count']}/{m['n_tasks_total']}) "
            f"| {m['mean_final_state_dist']:.1f} |")
    return "\n".join(lines)


def plot_summary(summary, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(summary)
    labels = [LABELS.get(n, n) for n in names]
    colors = ["#1f6e8c" if n.startswith("hybrid") else "#8497a7" for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    specs = [("Mean planning time per episode (s)", "episode_mean_s", 1),
             ("Task success (%)", "success_rate", 100),
             ("Peak allocated GPU memory (GiB)", "peak_mem_alloc_mb", 1/1024)]
    for ax, (title, key, scale) in zip(axes, specs):
        values = [summary[n][key] * scale for n in names]
        ax.barh(labels, values, color=colors)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlim(0, 100 if key == "success_rate" else max(values) * 1.25)
        ax.spines[["top", "right"]].set_visible(False)
        for i, value in enumerate(values):
            ax.text(value + ax.get_xlim()[1] * .015, i, f"{value:.1f}" if scale == 100 else f"{value:.2f}", va="center", fontsize=10)
    fig.suptitle("600 sampled PushT tasks per method across 3 seeds, RTX 5090", fontsize=12)
    fig.savefig(target, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    raw = args.source.read_bytes()
    data = json.loads(raw)
    summary, details = audit_results(data)
    table = markdown_table(summary, details)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        source = args.source.resolve()
        source_label = str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source)
        report = {"source": source_label, "source_sha256": hashlib.sha256(raw).hexdigest(),
                  "gpu": data["gpu"], "args": data["args"], "summary": summary, "details": details}
        (args.out_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.out_dir / "table.md").write_text(table + "\n\nSpeedup = full mean episode planning time / method mean episode planning time.\n"
            "95% CI uses the original paired task bootstrap (5,000 resamples, seed 0).\n"
            "MiB fields are converted to GiB by dividing by 1024. Simulator time is excluded.\n")
        with (args.out_dir / "metrics.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["method", "episode_mean_s", "episode_median_s", "step_median_s", "step_p95_s", "speedup", "peak_allocated_gib", "success_count", "n_tasks", "success_rate"])
            for name, m in summary.items():
                writer.writerow([name, m["episode_mean_s"], m["episode_median_s"], m["step_median_s"], m["step_p95_s"], m["speedup_vs_base"], m["peak_mem_alloc_mb"]/1024, details[name]["success_count"], m["n_tasks_total"], m["success_rate"]])
        if args.plot:
            plot_summary(summary, args.out_dir / "comparison.png")
    print(table)
    print("\nPASS: raw arrays and every stored summary metric agree; seed order and task counts align.")
    print("Task identity pairing relies on the producer's deterministic sampler; historical task IDs are absent.")


if __name__ == "__main__":
    main()
