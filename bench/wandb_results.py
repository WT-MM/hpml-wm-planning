"""Standard-library adapters for saved evaluation JSON. No model or W&B imports."""

import math
from statistics import fmean, median, quantiles, stdev


def scalar_metrics(value, prefix):
    """Expose recorded scalar leaves. Arrays stay in tables and the artifact."""
    require(isinstance(value, dict), f"{prefix} must be an object")
    metrics = {}
    for key, item in value.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(item, dict):
            metrics.update(scalar_metrics(item, name))
        elif isinstance(item, (int, float, bool)):
            metrics[name] = item
    return metrics


def row_table(rows):
    """Union columns so missing measurements stay null, including OOM rows."""
    columns = sorted({key for row in rows for key in row})
    return {"columns": columns, "data": [[row.get(key) for key in columns] for row in rows]}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_items(value):
    require(isinstance(value, str), "expected a comma-separated string")
    items = [item.strip() for item in value.split(",") if item.strip()]
    require(len(items) == len(set(items)), f"duplicate entries in {value}")
    return items


def positive_int(value, field):
    require(type(value) is int and value > 0, f"{field} must be a positive integer")
    return value


def number(value, field, minimum=0, maximum=math.inf):
    require(type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum,
            f"invalid numeric value for {field}")
    return value


def vector(record, key, size=None):
    values = record[key]
    require(isinstance(values, list) and values and (size is None or len(values) == size),
            f"missing or wrong-length array for {key}")
    for value in values:
        if key == "success":
            require(type(value) is bool, "success must contain booleans")
        else:
            number(value, key, minimum=-math.inf if key in ("full_objective", "final_obj") else 0)
    return values


def check_metric(record, key, expected):
    """Cross-check a stored statistic without replacing it with a recomputation."""
    require(math.isclose(number(record[key], key), expected, rel_tol=1e-8, abs_tol=1e-12),
            f"{key} disagrees with recorded samples")


def p95(samples):
    # Inclusive quantiles have the same linear interpolation as numpy.percentile.
    return quantiles(samples, n=100, method="inclusive")[94] if len(samples) > 1 else samples[0]


def check_planbench_summary(variant, meta):
    """Validate optional legacy scalars without filling in absent measurements."""
    latencies = variant.get("latency_s")
    for key, statistic in (
        ("latency_mean_s", fmean), ("latency_median_s", median), ("latency_p95_s", p95),
        ("latency_max_s", max), ("latency_std_s", lambda xs: stdev(xs) if len(xs) > 1 else 0.0),
    ):
        if variant.get(key) is not None:
            if latencies:
                check_metric(variant, key, statistic(latencies))
            else:
                number(variant[key], key)
    if variant.get("success_rate") is not None:
        number(variant["success_rate"], "success_rate", maximum=1)
        if variant.get("success"):
            check_metric(variant, "success_rate", fmean(variant["success"]))
    for key in ("peak_mem_alloc_mb", "peak_mem_reserved_mb"):
        if variant.get(key) is not None:
            number(variant[key], key)
    logs = variant.get("eval_logs") or {}
    require(isinstance(logs, dict), "eval_logs must be an object")
    if logs.get("success_rate") is not None and variant.get("success"):
        check_metric(logs, "success_rate", fmean(variant["success"]))
    if logs.get("mean_state_dist") is not None and variant.get("state_dist"):
        # The simulator can reduce these distances in single precision.
        distance = number(logs["mean_state_dist"], "mean_state_dist")
        require(math.isclose(distance, fmean(variant["state_dist"]), rel_tol=1e-6, abs_tol=1e-8),
                "mean_state_dist disagrees with recorded samples")
    if latencies and meta.get("cem_opt_steps") is not None:
        seconds = median(latencies)
        iterations = positive_int(meta["cem_opt_steps"], "cem_opt_steps")
        if variant.get("per_cem_iter_median_ms") is not None:
            check_metric(variant, "per_cem_iter_median_ms", seconds * 1000 / iterations)
        if variant.get("candidates_per_s") is not None and meta.get("batch_candidates") is not None:
            require(seconds > 0, "zero median latency for throughput")
            candidates = positive_int(meta["batch_candidates"], "batch_candidates")
            check_metric(variant, "candidates_per_s", candidates * iterations / seconds)


def task_data(record, fields, count):
    arrays = [vector(record, key, count) for key in fields]
    table = {"columns": ["task_index", *fields],
             "data": [[i, *values] for i, values in enumerate(zip(*arrays))]}
    history = [{"task": i, **{f"task/{key}": record[key][i] for key in fields}} for i in range(count)]
    return table, history


def method_settings(name, args):
    """Expose the overrides encoded by specplan_eval's method labels alongside raw args."""
    kind, *options = name.split(":")
    n, k = args["num_samples"], args["topk"]
    if kind.startswith("few"):
        n = int(kind[3:])
        k = max(2, min(n - 1, round(k * n / args["num_samples"])))
        kind = "few"
    if kind in ("full", "few"):
        require(not options, f"unexpected options in {name}")
    else:
        require(kind in ("online", "refg", "norefg", "hybrid") and options, f"unknown method {name}")
    settings = {"kind": kind, "num_samples": n, "topk": k}
    for option in options:
        if option.startswith("k"):
            settings["num_samples"] = int(option[1:])
        elif option.startswith("m"):
            first, _, later = option[1:].partition("-")
            settings["verify_m"] = int(first)
            if later:
                settings.update(verify_m_later=int(later), switch_iteration=args["opt_steps"] // 3)
        elif option != "std":
            raise ValueError(f"unknown method option in {name}")
    require(0 < k <= settings["num_samples"], f"invalid candidate budget for {name}")
    return settings


def check_step_times(record, max_steps, early_stop):
    """Check the evaluator's ordered sums, without adding inferred step labels."""
    steps = vector(record, "step_plan_s")
    offset = 0
    for duration, success in zip(record["episode_plan_s"], record["success"]):
        total = 0.0
        for _ in range(max_steps):
            require(offset < len(steps), "missing MPC steps")
            total += steps[offset]
            offset += 1
            if early_stop and success and math.isclose(total, duration):
                break
        require(math.isclose(total, duration), "step/episode totals differ")
    require(offset == len(steps), "extra MPC steps")


def mpc_summary(stats, base_mean, records):
    """Validate the pooled statistics. Publish the original numbers, including the bootstrap bounds."""
    latencies = [t for r in records for t in r["episode_plan_s"]]
    step_latencies = [t for r in records for t in r["step_plan_s"]]
    success_rates = [fmean(r["success"]) for r in records]
    avg = fmean(latencies)
    require(avg > 0, "zero mean episode duration")
    require(positive_int(stats["n_seeds"], "n_seeds") == len(records)
            and positive_int(stats["n_tasks_total"], "n_tasks_total") == len(latencies),
            "summary counts disagree with records")
    expected = {
        "episode_mean_s": avg,
        "episode_median_s": median(latencies),
        "episode_p95_s": p95(latencies),
        "step_median_s": median(step_latencies),
        "step_p95_s": p95(step_latencies),
        "speedup_vs_base": base_mean / avg,
        "success_rate": fmean(x for r in records for x in r["success"]),
        "success_rate_seed_std": stdev(success_rates) if len(records) > 1 else 0.0,
        "mean_final_state_dist": fmean(x for r in records for x in r["final_state_dist"]),
        "peak_mem_alloc_mb": max(r["peak_mem_alloc_mb"] for r in records),
        "candidates_per_s": sum(r["total_candidates"] for r in records) / max(sum(latencies), 1e-9),
    }
    for key, value in expected.items():
        check_metric(stats, key, value)
    lo, hi = vector(stats, "speedup_ci95", 2)
    require(0 < lo <= hi, "invalid speedup_ci95")
    summary = {f"recorded/{key}": stats[key] for key in ("n_seeds", "n_tasks_total", *expected)}
    summary.update({"recorded/speedup_ci95_low": lo, "recorded/speedup_ci95_high": hi})
    return summary


EPISODE_FIELDS = ("episode_plan_s", "success", "final_state_dist", "final_obj")


def specplan_methods(result):
    """Validate the pooled metrics for both report tables and W&B imports."""
    args, runs, summaries = result["args"], result["runs"], result["summary"]
    methods = csv_items(args["methods"])
    seeds = [int(s) for s in csv_items(args["seeds"])]
    n = positive_int(args["n_tasks"], "n_tasks")
    max_steps = positive_int(args["mpc_steps"], "mpc_steps")
    positive_int(args["num_samples"], "num_samples")
    positive_int(args["topk"], "topk")
    positive_int(args["opt_steps"], "opt_steps")
    require("early_stop" not in args or type(args["early_stop"]) is bool, "invalid early_stop")
    require(methods and set(runs) == set(summaries) == set(methods), "incomplete SpecPlan methods or summaries")
    require(seeds and len(set(seeds)) == len(seeds), "expected distinct seeds")
    # specplan_eval passes methods[0] to aggregate_mpc_results, even for ablations.
    base = methods[0]
    base_mean = number(summaries[base]["episode_mean_s"], "baseline episode_mean_s")
    for name in methods:
        records, stats = runs[name], summaries[name]
        require(isinstance(records, list) and len(records) == len(seeds), f"{name}: incomplete seed records")
        for seed, record in zip(seeds, records):
            require(type(record["seed"]) is int and record["seed"] == seed, f"{name}: mismatched seed order")
            for key in EPISODE_FIELDS:
                vector(record, key, n)
            check_step_times(record, max_steps, args.get("early_stop"))
            number(record["peak_mem_alloc_mb"], "peak_mem_alloc_mb")
            # norefg:std does no full-model evaluations inside CEM.
            candidates = record["total_candidates"]
            require(type(candidates) is int and candidates >= 0, f"{name}: invalid total_candidates")
        try:
            summary = mpc_summary(stats, base_mean, records)
            if name == base:
                require(stats["speedup_ci95"] == [1, 1], "baseline speedup interval must be [1, 1]")
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        config = {"variant": name, "baseline": base, "speedup_basis": "mean episode_plan_s",
                  "method": method_settings(name, args), "benchmark": {"args": args, "gpu": result["gpu"]}}
        yield config, summary


def specplan_eval(result):
    """Keep the flat step series separate from the per-episode records."""
    for config, summary in specplan_methods(result):
        episodes, steps, seed_rows = [], [], []
        for record in result["runs"][config["variant"]]:
            seed, flat = record["seed"], record["step_plan_s"]
            n = len(record["success"])
            seed_rows.append({"seed": seed, "n_episodes": n, "n_steps": len(flat),
                              "total_candidates": record["total_candidates"],
                              "peak_mem_alloc_mb": record["peak_mem_alloc_mb"]})
            episodes.extend({"seed": seed, "episode_in_seed": i, **{k: record[k][i] for k in EPISODE_FIELDS}}
                            for i in range(n))
            steps.extend({"seed": seed, "step_in_seed": i, "step_plan_s": t} for i, t in enumerate(flat))
        history = [{"episode_index": i, **{f"episode/{k}": row[k] for k in EPISODE_FIELDS}}
                   for i, row in enumerate(episodes)]
        history.extend({"step_index": i, "step/step_plan_s": row["step_plan_s"]} for i, row in enumerate(steps))
        yield {
            "config": config,
            "summary": summary,
            "tables": {"seeds": row_table(seed_rows), "episodes": row_table(episodes), "steps": row_table(steps)},
            "series": history, "axes": {"episode": "episode_index", "step": "step_index"},
        }


def multigpu(result):
    args, devices, bounds = result["args"], result["devices"], result["bounds"]
    n = positive_int(args["n_tasks"], "n_tasks")
    require(devices == csv_items(args["devices"]) and len(devices) >= 2, "inconsistent devices")
    require(result["variant"] == args["variant"], "inconsistent multi-GPU variant")
    require(len(bounds) == len(devices), "expected a partition per device")
    offset = 0
    for start, end in bounds:
        require(type(start) is int and type(end) is int and start == offset < end, "invalid GPU partition")
        offset = end
    require(offset == args["num_samples"], "GPU partitions disagree with num_samples")
    multi = f"{len(devices)}gpu"
    check = "selfcheck_1gpu_vs_mgpu_max_action_diff"
    benchmark = {k: result[k] for k in ("args", "devices", "bounds", "variant")}
    for mode in ("1gpu", multi):
        record = result[mode]
        tasks, history = task_data(record, ("latency_s",), n)
        latency = record["latency_s"]
        require(fmean(latency) > 0, f"{mode}: zero mean latency")
        check_metric(record, "latency_median_s", median(latency))
        check_metric(record, "latency_p95_s", p95(latency))
        # Only the aggregate was saved, so check the possible fractions
        # without inventing any per-task outcomes.
        successes = n * number(record["success_rate"], "success_rate", maximum=1)
        require(math.isclose(successes, round(successes)), f"{mode}: success_rate disagrees with n_tasks")
        number(record["mean_state_dist"], "mean_state_dist")
        summary = {f"recorded/{k}": record[k] for k in
                   ("latency_median_s", "latency_p95_s", "success_rate", "mean_state_dist")}
        summary[f"recorded/{check}"] = number(result[check], check)
        if mode == multi:
            key = "speedup_mgpu_vs_1gpu"
            check_metric(result, key, fmean(result["1gpu"]["latency_s"]) / fmean(latency))
            summary[f"recorded/{key}"] = result[key]
        # Memory was sampled on every device even during the single-GPU run.
        memory = vector(record, "peak_mem_per_gpu_mb", len(devices))
        summary.update({f"recorded/peak_mem_per_gpu_mb/{i}": mb for i, mb in enumerate(memory)})
        yield {
            "config": {"variant": mode, "baseline": "1gpu", "benchmark": benchmark,
                       "gpu_count": 1 if mode == "1gpu" else len(devices), "speedup_basis": "mean latency_s"},
            "summary": summary,
            "tables": {"tasks": tasks, "memory": row_table([
                {"device": d, "peak_mem_per_gpu_mb": mb} for d, mb in zip(devices, memory)])},
            "series": history, "axes": {"task": "task"},
        }


def probe_phase0(result):
    """Keep diagnostics separate from end-to-end latency and success measurements."""
    probe, audit = result["cem_probe"], result["sdpa_audit"]
    require(isinstance(probe["controls_by_iter"], dict) and probe["controls_by_iter"], "missing controls")
    benchmark = {"args": result["args"], "gpu": result["gpu"]}
    for key in ("probe_iters", "ranks", "recall_ms"):
        # recall_ms are candidate cutoffs, not millisecond timings.
        benchmark[key] = vector(probe, key)
        require(all(type(x) is int for x in probe[key]) and len(set(probe[key])) == len(probe[key]),
                f"invalid {key}")
    summary = {}
    for key in ("selfcheck", "batch1_diff", "sdpa_audit"):
        summary.update(scalar_metrics(result[key], key))
    timings = probe["timings_ms"]
    summary.update(scalar_metrics(timings, "timings_ms"))
    kernels = [{"variant": name, **kernel} for name, row in audit.items() if isinstance(row, dict)
               for kernel in row["attn_kernels"]]
    svd, oracle, controls = [], [], []
    for i in probe["probe_iters"]:
        key = str(i)
        svd.append({"iteration": i, **scalar_metrics(probe["svd_by_iter"][key], "")})
        for rank in probe["ranks"]:
            row = probe["oracle_rank_by_iter"][key][str(rank)]
            oracle.append({"iteration": i, "rank": rank, **scalar_metrics(row or {}, "")})
        for name, by_iter in probe["controls_by_iter"].items():
            # online_ridge has no history at iteration zero. Preserve the null row.
            controls.append({"iteration": i, "control": name, **scalar_metrics(by_iter[key] or {}, "")})
    tables = {"svd": row_table(svd), "oracle": row_table(oracle), "controls": row_table(controls),
              "timings_ms": row_table([{"method": k, **(v or {})} for k, v in timings.items()])}
    if kernels:
        tables["attention_kernels"] = row_table(kernels)
    yield {"config": {"variant": "phase0", "benchmark": benchmark}, "summary": summary,
           "tables": tables, "series": [], "axes": {}}


def draftscan(result):
    """The scan is shared across plans. Store its tables just once with full."""
    args, scan, plans = result["args"], result["scan"], result["plans"]
    n = positive_int(args["n_tasks"], "n_tasks")
    iterations = positive_int(args["opt_steps"], "opt_steps")
    samples = positive_int(args["num_samples"], "num_samples")
    require(isinstance(scan, dict) and scan and set(scan) == set(csv_items(args["drafts"])),
            "incomplete draft scan")
    # The producer also writes intermediate files after each plan.
    expected = {"full", *(f"few{x}" for x in csv_items(args["few"]))}
    expected.update(f"dv:{d}:m{m}" for d in csv_items(args["plan_drafts"]) if d in scan
                    for m in csv_items(args["verify_m"]))
    require(set(plans) == expected, "incomplete draft plans")
    scan_rows, recall, curves = [], [], []
    cutoffs = {m for m in csv_items(args["recall_m"]) if int(m) <= samples}
    for draft, data in scan.items():
        scan_rows.append({
            "draft": draft, "tokens": positive_int(data["tokens"], "tokens"),
            "ctx": positive_int(data["ctx"], "ctx"), "cost_vs_full": number(data["cost_vs_full"], "cost_vs_full"),
            "draft_ms_per_iter": number(data["draft_ms_per_iter"], "draft_ms_per_iter"),
            "spearman_mean": number(data["spearman_mean"], "spearman_mean", -1, 1),
        })
        require(isinstance(data["recall"], dict) and set(data["recall"]) == cutoffs,
                f"{draft}: incomplete recall thresholds")
        for m, stats in data["recall"].items():
            pair = {"draft": draft, "m": int(m)}
            recall.append({**pair, **{k: number(stats[k], k, maximum=1) for k in ("mean", "min", "exact_share")}})
            values = vector(stats, "by_iteration", iterations)
            require(max(values) <= 1, "invalid recall")
            curves.extend({**pair, "iteration": i, "recall": v} for i, v in enumerate(values))

    benchmark = {k: result[k] for k in ("args", "gpu", "tokens_per_frame", "num_hist")}
    base = median(vector(plans["full"], "latency_s", n))
    for name, plan in plans.items():
        fields = ("latency_s", "full_objective", "success", "state_dist")
        tasks, history = task_data(plan, fields, n)
        tables = {"tasks": tasks}
        latency = median(plan["latency_s"])
        require(latency > 0, f"{name}: zero median latency")
        settings = {k: plan[k] for k in ("N", "topk", "draft", "verify_m")}
        expected_n = int(name[3:]) if name.startswith("few") else samples
        require(plan["N"] == expected_n and positive_int(plan["topk"], "topk") <= expected_n,
                f"{name}: inconsistent plan budget")
        if name.startswith("dv:"):
            require(name == f"dv:{plan['draft']}:m{plan['verify_m']}", f"{name}: inconsistent draft settings")
        else:
            require(plan["draft"] is None and plan["verify_m"] is None, f"{name}: unexpected draft settings")
        summary = {
            "derived/latency_median_s": latency, "derived/speedup_vs_full": base / latency,
            "derived/success_rate": fmean(plan["success"]), "derived/mean_state_dist": fmean(plan["state_dist"]),
            "derived/mean_full_objective": fmean(plan["full_objective"]),
            **scalar_metrics(result["check"], "check"),
        }
        if name == "full":
            summary["recorded/full_ms_per_iter"] = number(result["full_ms_per_iter"], "full_ms_per_iter")
            tables.update(scan=row_table(scan_rows), recall=row_table(recall), recall_by_iteration=row_table(curves))
        yield {
            "config": {"variant": name, "baseline": "full", "benchmark": benchmark,
                       "plan": settings, "speedup_basis": "median latency_s"},
            "summary": summary, "tables": tables, "series": history, "axes": {"task": "task"},
        }
