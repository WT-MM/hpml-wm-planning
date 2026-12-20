#!/usr/bin/env python3
"""Import saved HPML evaluation results without loading the model or running benchmarks."""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import wandb_results as adapters
else:  # python bench/report/import_wandb.py
    import wandb_results as adapters


IMPORT_SCHEMA = 2
ROOT = Path(__file__).resolve().parents[2]
# These arrays are indexed by paired task in planbench.run_variant, not repetitions.
TASK_FIELDS = ("latency_s", "success", "state_dist", "cem_loss_trace", "actions")


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def shown_path(path):
    """Repo-relative inside the repository, else folder/file: never an absolute local path (the project is public)."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return f"{path.parent.name}/{path.name}"


scalar_metrics = adapters.scalar_metrics
row_table = adapters.row_table


def series(variant, scaling_rows):
    """Per-task and per-K rows: W&B plots history against a custom axis, not table columns."""
    scalar = [key for key in TASK_FIELDS if key in variant and key not in ("actions", "cem_loss_trace")]
    traces = variant.get("cem_loss_trace", [])
    rows = [{"task": i, **{f"task/{key}": variant[key][i] for key in scalar},
             **({"task/final_cem_loss": traces[i][-1]} if i < len(traces) and traces[i] else {})}
            for i in range(len(variant[scalar[0]]) if scalar else 0)]
    rows += [{"K": row["K"], **{f"rollout/{key}": value for key, value in row.items()
                                if key not in ("variant", "K") and type(value) in (int, float)}}
             for row in scaling_rows if "K" in row and not row.get("oom")]
    return rows


def validate_document(result):
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    if not isinstance(result.get("meta"), dict):
        raise ValueError("meta must be an object")
    variants = result.get("variants")
    if not isinstance(variants, dict) or not variants:
        raise ValueError("variants must be a nonempty object of recorded plan results")
    meta = result["meta"]
    n_tasks = meta.get("n_tasks")
    if n_tasks is not None and (type(n_tasks) is not int or n_tasks < 0):
        raise ValueError("meta.n_tasks must be a nonnegative integer")
    # PlanBench checkpoints after every variant. Newer files declare the
    # complete set up front, including the two extra variants in a merged run.
    declared = meta.get("variant_options")
    if declared is not None and (not isinstance(declared, dict) or declared.keys() != variants.keys()):
        raise ValueError("incomplete or inconsistent variants for meta.variant_options")
    for key in ("selfcheck", "reference", "profile_top_ops"):
        if key in result and not isinstance(result[key], dict):
            raise ValueError(f"{key} must be an object")
    if "scaling" in result and (
        not isinstance(result["scaling"], list)
        or any(not isinstance(row, dict) or not isinstance(row.get("variant"), str)
               for row in result["scaling"])
    ):
        raise ValueError("scaling must be an array of objects with variant names")
    for name, variant in variants.items():
        if not name or not isinstance(variant, dict):
            raise ValueError("each variant must have a nonempty name and an object of results")
        if "variant" in variant and variant["variant"] != name:
            raise ValueError(f"{name}: variant name disagrees with its key")
        lengths = set()
        for key in TASK_FIELDS:
            if key not in variant:
                continue
            values = variant[key]
            if not isinstance(values, list):
                raise ValueError(f"{name}.{key} must be an array")
            lengths.add(len(values))
            if key == "success" and any(type(x) is not bool for x in values):
                raise ValueError(f"{name}.success must contain booleans")
            if key in ("latency_s", "state_dist") and any(
                type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values
            ):
                raise ValueError(f"{name}.{key} must contain finite, nonnegative numbers")
            if key in ("actions", "cem_loss_trace") and any(not isinstance(x, list) for x in values):
                raise ValueError(f"{name}.{key} must contain arrays")
        if len(lengths) > 1:
            raise ValueError(f"{name}: per-task arrays have different lengths")
        if lengths and n_tasks is not None and lengths != {n_tasks}:
            raise ValueError(f"{name}: per-task arrays disagree with meta.n_tasks")
        try:
            adapters.check_planbench_summary(variant, meta)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    for name, rows in result.get("profile_top_ops", {}).items():
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"profile_top_ops.{name} must be an array of objects")


def planbench(result):
    validate_document(result)
    for name, variant in result["variants"].items():
        fields = [key for key in TASK_FIELDS if key in variant]
        tables = {}
        if fields:
            n_tasks = len(variant[fields[0]])
            tables["tasks"] = {
                "columns": ["task_index", *fields],
                "data": [[i, *(variant[key][i] for key in fields)] for i in range(n_tasks)],
            }
        for section in ("scaling", "profile_top_ops"):
            rows = ([row for row in result.get(section, []) if row["variant"] == name]
                    if section == "scaling" else result.get(section, {}).get(name, []))
            if rows:
                tables[section] = row_table(rows)
        summary = scalar_metrics(variant, "recorded")
        # Keep the whole selfcheck namespace: official_rerun is a noise check,
        # not an invented equivalence check for the official variant.
        for section in ("selfcheck", "reference"):
            summary.update(scalar_metrics(result.get(section, {}), section))
        official = result["variants"].get("official", {})
        if official.get("latency_mean_s") and variant.get("latency_mean_s"):
            # The one derived metric, kept apart by its prefix: the project's headline number.
            summary["derived/speedup_vs_official"] = official["latency_mean_s"] / variant["latency_mean_s"]
        yield {
            "config": {"variant": name, "benchmark": result["meta"]},
            "summary": summary,
            "tables": tables,
            "series": series(variant, [row for row in result.get("scaling", []) if row["variant"] == name]),
        }


# Filenames are only for directory discovery. Explicit files are identified by content.
FORMATS = {
    "planbench": ("results.json", {"meta", "variants"}, planbench),
    "specplan_eval": ("specplan_eval.json", {"args", "gpu", "runs", "summary"}, adapters.specplan_eval),
    "multigpu": ("multigpu.json", {"args", "devices", "bounds", "1gpu"}, adapters.multigpu),
    "probe_phase0": ("probe_phase0.json", {"args", "cem_probe", "sdpa_audit"}, adapters.probe_phase0),
    "draftscan": ("draftscan.json", {"args", "scan", "plans"}, adapters.draftscan),
}


def resolve_result_file(path):
    path = Path(path).expanduser()
    if not path.is_dir():
        return path
    matches = [path / filename for filename, _, _ in FORMATS.values() if (path / filename).is_file()]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one supported result file, found {len(matches)}. Specify a JSON file.")
    return matches[0]


def detect_format(result):
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    matches = [key for key, (_, fields, _) in FORMATS.items() if fields <= result.keys()]
    if len(matches) != 1:
        raise ValueError("unsupported, incomplete or ambiguous result format")
    if matches[0] != "planbench" and not isinstance(result["args"], dict):
        raise ValueError("args must be an object")
    if matches[0] == "specplan_eval" and "methods" not in result["args"]:
        raise ValueError("unsupported evaluation schema. SpecPlan requires args.methods")
    return matches[0]


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON keys would discard recorded data")
    return obj


def build_plans(path):
    """Validate once and build the exact payload shared by dry-run and upload."""
    path = resolve_result_file(path)
    source_bytes = path.read_bytes()
    result = json.loads(source_bytes, object_pairs_hook=unique_keys)
    # Reject NaN/Infinity even in fields retained only in the artifact.
    source_hash = digest(result)
    raw_hash = hashlib.sha256(source_bytes).hexdigest()
    try:
        kind = detect_format(result)
        _, _, adapter = FORMATS[kind]
        plans = list(adapter(result))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{shown_path(path)}: invalid result ({error})") from error
    for plan in plans:
        config = plan["config"]
        name = config["variant"]
        # Existing planbench IDs and payloads are already in use on the dashboard.
        identity = {"source_sha256": source_hash, "variant": name}
        if kind != "planbench":
            identity["format"] = kind
            config["format"] = kind
            config["role"] = "diagnostic"
            if "baseline" in config:
                config["role"] = "baseline" if name == config["baseline"] else "comparison"
        config["import"] = {
            "schema_version": 1 if kind == "planbench" else IMPORT_SCHEMA,
            "historical": True,
            "experiments_executed": False,
            "source_sha256": source_hash,
            "source_file": shown_path(path),
            "source_bytes_sha256": raw_hash,
            "timestamp_semantics": "W&B timestamps describe import time; no experiment timestamp is inferred",
        }
        plan.update({
            "id": "hist-" + digest(identity)[:32],
            "name": f"historical-{path.parent.name}-{name}",
            "group": f"historical-{source_hash[:16]}",
            # Original bytes are held separately to snapshot precisely what was validated.
            "source_bytes": source_bytes,
        })
    return plans


def collect_plans(paths):
    """Deduplicate copies. A merged file and its inputs have different document IDs."""
    plans, measured = {}, {}
    for path in paths:
        for plan in build_plans(path):
            if plan["id"] in plans:
                continue
            config = plan["config"]
            tasks = plan["tables"].get("tasks")
            if "format" not in config and tasks and "latency_s" in tasks["columns"]:
                key = (config["variant"], digest(tasks))
                merged = "merged" in config["benchmark"]
                source = config["import"]["source_file"]
                if key in measured and (merged or measured[key][0]):
                    raise ValueError(f"{source} and {measured[key][1]} overlap for {config['variant']}. "
                                     "Choose the merged file or its original inputs.")
                measured[key] = (merged, source)
            plans[plan["id"]] = plan
    return list(plans.values())


def check_table_limits(plans, wandb):
    """Check the whole batch before starting a run or uploading any source artifact."""
    for plan in plans:
        for name, table in plan["tables"].items():
            if len(table["data"]) > wandb.Table.MAX_ARTIFACT_ROWS:
                raise ValueError(f"{plan['name']}/{name} exceeds W&B's Table row limit")


def upload_plan(plan, wandb, entity, project):
    """Resume a deterministic ID; finished imports never append measurements."""
    # This entry point can also be called directly outside the CLI batch.
    check_table_limits([plan], wandb)
    config = plan["config"]
    tags = ["historical", "imported", config["variant"]]
    if "format" in config:
        tags.extend([config["format"], config["role"]])
    with wandb.init(
        entity=entity, project=project, id=plan["id"], resume="allow", mode="online",
        group=plan["group"], job_type="historical-import",
        tags=tags,
        notes=("Imported historical benchmark results. No experiments were executed. "
               "Hardware and software in config.benchmark are recorded source metadata. "
               "W&B run timestamps and runtime belong to the import, not the experiment."),
        config={}, save_code=False,
        settings=wandb.Settings(
            x_disable_stats=True, x_disable_meta=True, x_disable_machine_info=True, disable_git=True,
            disable_code=True, console="off",
        ),
    ) as run:
        if run.resumed:
            previous = run.config.get("import", {})
            if (previous.get("source_sha256") != config["import"]["source_sha256"]
                    or run.config.get("variant") != config["variant"]
                    or run.config.get("format") != config.get("format")):
                raise ValueError(f"run ID collision for {plan['id']}")
            if run.summary.get("import/complete") is True:
                print(f"Skipped completed import: {entity}/{project}/{plan['id']}")
                return
            if isinstance(run.step, int) and run.step > 0:
                raise ValueError(f"partial history for {plan['id']}. Inspect the run before retrying.")
            if previous.get("source_bytes_sha256") != config["import"]["source_bytes_sha256"]:
                raise ValueError(f"source bytes changed for unfinished import {plan['id']}. Retry the original file.")
        else:
            # init() can drop empty nested options (e.g. the official baseline)
            # and merge new metadata into a resumed run before we can check it.
            run.name = plan["name"]
            run.config.update(config)
        # Retain the complete original document, including unrecognized fields.
        with tempfile.TemporaryDirectory(prefix="hpml-wandb-") as temp:
            source = Path(temp) / FORMATS[config.get("format", "planbench")][0]
            source.write_bytes(plan["source_bytes"])
            artifact = wandb.Artifact(
                "historical-results-" + plan["config"]["import"]["source_sha256"],
                type="benchmark-results", metadata={"historical": True},
            )
            artifact.add_file(str(source), name=source.name)
            run.log_artifact(artifact).wait()
        tables = {}
        for name, table in plan["tables"].items():
            # Nested actions/traces use lossless JSON text in Table cells.
            data = [[canonical_json(x) if isinstance(x, (dict, list)) else x for x in row]
                    for row in table["data"]]
            tables[name] = wandb.Table(columns=table["columns"], data=data)
        if tables:
            run.log(tables)
        for prefix, axis in plan.get("axes", {"task": "task", "rollout": "K"}).items():
            run.define_metric(f"{prefix}/*", step_metric=axis)
        for row in plan["series"]:
            run.log(row)
        run.summary.update(plan["summary"])
        run.summary["import/complete"] = True
    print(f"Imported: {entity}/{project}/{plan['id']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", action="extend", required=True,
                        help="JSON files or single-experiment directories; may be repeated")
    parser.add_argument("--entity", help="W&B user or team (required for upload)")
    parser.add_argument("--project", default="hpml-wm-planning")
    parser.add_argument("--dry-run", action="store_true",
                        help="print validated payloads as JSON; no SDK, authentication, or network")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.entity:
        parser.error("--entity is required for upload")
    if (not args.project or "/" in args.project
            or (args.entity is not None and (not args.entity or "/" in args.entity))):
        parser.error("entity and project must be nonempty names without slashes")
    try:
        # Validate every input before making any W&B calls, and deduplicate copies.
        plans = collect_plans(args.results)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.dry_run:
        public_plans = [{k: v for k, v in plan.items() if k != "source_bytes"} for plan in plans]
        print(json.dumps({"entity": args.entity, "project": args.project, "runs": public_plans}, indent=2,
                         allow_nan=False))
        return 0
    # Upload relies on online resume semantics. Never override a user's
    # offline/disabled setting with the explicit online mode in upload_plan.
    if os.environ.get("WANDB_MODE", "online").lower() != "online":
        parser.error("WANDB_MODE prevents online imports. Use --dry-run to preview locally.")
    try:
        import wandb
    except ImportError:
        parser.error("install W&B with: python -m pip install -r requirements-wandb.txt")
    try:
        check_table_limits(plans, wandb)
        for plan in plans:
            upload_plan(plan, wandb, args.entity, args.project)
    except Exception as error:
        print(f"Import failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
