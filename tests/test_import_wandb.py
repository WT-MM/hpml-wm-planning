"""CPU-only importer tests; no W&B installation, credentials or network needed."""

import contextlib
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import fmean, median
from unittest.mock import MagicMock, patch

from bench.report import import_wandb as importer


ROOT = Path(__file__).resolve().parents[1]
# Named fixtures: a new folder under results/ must not change what these tests count.
RESULTS = [ROOT / "results" / name / "results.json" for name in ("mid_seed99", "smoke")]
DATA = ROOT / "results"
MPC = DATA / "mpc_final_3x200" / "specplan_eval.json"
MULTI = DATA / "sys_2gpu_eager" / "multigpu.json"
PROBE = DATA / "probe0_seed99" / "probe_phase0.json"
DRAFT = DATA / "draft1" / "draftscan.json"


def table_rows(plan, key):
    table = plan["tables"][key]
    return [dict(zip(table["columns"], row)) for row in table["data"]]


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "results.json"

    def write(self, result):
        self.path.write_text(json.dumps(result))
        return self.path

    def minimal(self):
        return {"meta": {}, "variants": {"test": {"latency_s": [2.0], "success": [False]}}}

    def test_existing_results_are_preserved(self):
        self.assertEqual(len(RESULTS), 2)
        all_ids = set()
        task_count = 0
        for path in RESULTS:
            before = path.read_bytes()
            result = json.loads(before)
            plans = importer.build_plans(path)
            self.assertEqual(len(plans), 4)
            for plan in plans:
                name = plan["config"]["variant"]
                variant = result["variants"][name]
                self.assertEqual(plan["config"]["benchmark"], result["meta"])
                self.assertEqual(plan["source_bytes"], before)
                self.assertTrue(plan["config"]["import"]["historical"])
                self.assertFalse(plan["config"]["import"]["experiments_executed"])
                table = plan["tables"]["tasks"]
                task_count += len(table["data"])
                scaled = [r for r in result["scaling"] if r["variant"] == name and not r.get("oom")]
                self.assertEqual(len(plan["series"]), len(table["data"]) + len(scaled))
                self.assertEqual(plan["series"][0]["task/latency_s"], variant["latency_s"][0])
                self.assertEqual(plan["series"][-1]["rollout/median_ms"], scaled[-1]["median_ms"])
                self.assertAlmostEqual(plan["summary"]["derived/speedup_vs_official"],
                                       result["variants"]["official"]["latency_mean_s"] / variant["latency_mean_s"])
                for column in importer.TASK_FIELDS:
                    index = table["columns"].index(column)
                    self.assertEqual([row[index] for row in table["data"]], variant[column])
                for metric in ("latency_median_s", "latency_mean_s", "latency_std_s", "latency_p95_s",
                               "latency_max_s", "per_cem_iter_median_ms", "candidates_per_s",
                               "peak_mem_alloc_mb", "peak_mem_reserved_mb", "success_rate"):
                    self.assertEqual(plan["summary"][f"recorded/{metric}"], variant[metric])
                self.assertIs(plan["summary"]["selfcheck/fp32_within_3x_noise_floor"], False)
                for section, expected in (
                    ("scaling", [r for r in result["scaling"] if r["variant"] == name]),
                    ("profile_top_ops", result["profile_top_ops"][name]),
                ):
                    table = plan["tables"][section]
                    actual = [dict(zip(table["columns"], row)) for row in table["data"]]
                    self.assertEqual(actual, expected)
                self.assertNotIn(plan["id"], all_ids)
                all_ids.add(plan["id"])
            self.assertEqual(path.read_bytes(), before)
        self.assertEqual(task_count, 72)

    def test_ids_ignore_location_format_and_key_order_but_track_content(self):
        result = self.minimal()
        first = importer.build_plans(self.write(result))[0]
        moved = Path(self.temp.name) / "copy.json"
        moved.write_text(json.dumps(result, sort_keys=True, indent=4))
        self.assertEqual(first["id"], importer.build_plans(moved)[0]["id"])
        result["variants"]["test"]["latency_s"] = [3.0]
        self.assertNotEqual(first["id"], importer.build_plans(self.write(result))[0]["id"])
        result["variants"]["other"] = result["variants"].pop("test")
        self.assertNotEqual(first["id"], importer.build_plans(self.write(result))[0]["id"])

    def test_public_planbench_id_and_merged_overlap(self):
        merged = DATA / "mid2_all"
        official = importer.build_plans(merged)[0]
        self.assertEqual(official["id"], "hist-404e985717e5e4e0f42a2a9b7dc46c8d")
        self.assertEqual(official["config"]["import"]["schema_version"], 1)
        self.assertEqual(len(importer.collect_plans([merged, merged / "results.json"])), 8)
        for original in ("mid2_seed99", "mid2c_seed99"):
            with self.assertRaisesRegex(ValueError, "overlap"):
                importer.collect_plans([DATA / original, merged])

    def test_final_mpc_pools_seeds_and_keeps_two_time_axes(self):
        result = json.loads(MPC.read_bytes())
        plans = importer.build_plans(MPC.parent)
        self.assertEqual(len(plans), 6)
        self.assertEqual([p["config"]["variant"] for p in plans], result["args"]["methods"].split(","))
        self.assertEqual(sum(len(p["tables"]["episodes"]["data"]) for p in plans), 3600)
        self.assertEqual(sum(len(p["tables"]["steps"]["data"]) for p in plans), 5744)
        self.assertEqual(plans[1]["config"]["method"]["topk"], 15)
        self.assertEqual(plans[-1]["config"]["method"], {
            "kind": "hybrid", "num_samples": 1000, "topk": 30, "verify_m": 90,
            "verify_m_later": 45, "switch_iteration": 10,
        })
        base = fmean(t for r in result["runs"]["full"] for t in r["episode_plan_s"])
        for plan in plans:
            config = plan["config"]
            name = config["variant"]
            self.assertEqual(config["benchmark"], {"args": result["args"], "gpu": result["gpu"]})
            self.assertEqual(config["baseline"], "full")
            self.assertEqual(config["role"], "baseline" if name == "full" else "comparison")
            records = result["runs"][name]
            seeds = table_rows(plan, "seeds")
            episodes, steps = table_rows(plan, "episodes"), table_rows(plan, "steps")
            self.assertEqual([r["seed"] for r in seeds], [99, 100, 101])
            self.assertEqual([r["n_episodes"] for r in seeds], [200, 200, 200])
            self.assertEqual([r["peak_mem_alloc_mb"] for r in seeds], [r["peak_mem_alloc_mb"] for r in records])
            self.assertEqual([r["total_candidates"] for r in seeds], [r["total_candidates"] for r in records])
            self.assertEqual(len(episodes), 600)
            self.assertEqual((episodes[200]["seed"], episodes[200]["episode_in_seed"]), (100, 0))
            for field in ("success", "final_obj", "episode_plan_s", "final_state_dist"):
                self.assertEqual([e[field] for e in episodes], [v for r in records for v in r[field]])
            self.assertEqual(steps, [{"seed": r["seed"], "step_in_seed": i, "step_plan_s": t}
                                     for r in records for i, t in enumerate(r["step_plan_s"])])
            history = plan["series"]
            self.assertEqual(plan["axes"], {"episode": "episode_index", "step": "step_index"})
            self.assertEqual([r["episode_index"] for r in history[:600]], list(range(600)))
            self.assertEqual([r["step_index"] for r in history[600:]], list(range(len(steps))))
            self.assertEqual([r["episode/episode_plan_s"] for r in history[:600]],
                             [e["episode_plan_s"] for e in episodes])
            self.assertEqual(history[600:], [{"step_index": i, "step/step_plan_s": row["step_plan_s"]}
                                             for i, row in enumerate(steps)])
            summary = result["summary"][name].copy()
            lo, hi = summary.pop("speedup_ci95")
            summary.update(speedup_ci95_low=lo, speedup_ci95_high=hi)
            self.assertEqual(plan["summary"], {f"recorded/{k}": v for k, v in summary.items()})
            self.assertAlmostEqual(summary["speedup_vs_base"], base / fmean(e["episode_plan_s"] for e in episodes))
            self.assertAlmostEqual(summary["success_rate"], fmean(e["success"] for e in episodes))
            self.assertEqual(summary["peak_mem_alloc_mb"], max(r["peak_mem_alloc_mb"] for r in records))

    def test_specplan_baseline_is_declared_order_and_zero_is_a_measurement(self):
        path = DATA / "spec_rank_ablation32" / "specplan_eval.json"
        result = json.loads(path.read_bytes())
        # A JSON formatter may reorder the runs and summary dictionaries.
        self.path.write_text(json.dumps(result, sort_keys=True))
        plans = importer.build_plans(self.path)
        self.assertEqual([p["id"] for p in plans], [p["id"] for p in importer.build_plans(path)])
        self.assertTrue(all(p["config"]["baseline"] == "refg:std" for p in plans))
        self.assertEqual(plans[0]["config"]["role"], "baseline")
        early = importer.build_plans(DATA / "spec_h5_all32_clean")
        zero = next(p for p in early if p["config"]["variant"] == "norefg:std")
        self.assertNotIn("early_stop", zero["config"]["benchmark"]["args"])
        self.assertEqual(table_rows(zero, "seeds")[0]["total_candidates"], 0)
        self.assertEqual(zero["summary"]["recorded/candidates_per_s"], 0.0)

    def test_multigpu_compares_means_and_retains_idle_device(self):
        for path in (MULTI, DATA / "sys_2gpu_compile" / "multigpu.json"):
            result = json.loads(path.read_bytes())
            single, multi = importer.build_plans(path)
            metric = "recorded/speedup_mgpu_vs_1gpu"
            self.assertNotIn(metric, single["summary"])
            self.assertEqual(multi["summary"][metric], result["speedup_mgpu_vs_1gpu"])
            self.assertAlmostEqual(multi["summary"][metric],
                                   fmean(result["1gpu"]["latency_s"]) / fmean(result["2gpu"]["latency_s"]))
            for n, plan in enumerate((single, multi), 1):
                mode = result[f"{n}gpu"]
                self.assertEqual(plan["config"]["baseline"], "1gpu")
                self.assertEqual(plan["config"]["gpu_count"], n)
                self.assertEqual(plan["config"]["benchmark"]["bounds"], result["bounds"])
                self.assertEqual(plan["tables"]["tasks"]["columns"], ["task_index", "latency_s"])
                self.assertEqual([r["task/latency_s"] for r in plan["series"]], mode["latency_s"])
                self.assertEqual([r["peak_mem_per_gpu_mb"] for r in table_rows(plan, "memory")],
                                 mode["peak_mem_per_gpu_mb"])
                for i, value in enumerate(mode["peak_mem_per_gpu_mb"]):
                    self.assertEqual(plan["summary"][f"recorded/peak_mem_per_gpu_mb/{i}"], value)
                self.assertEqual(plan["summary"]["recorded/success_rate"], mode["success_rate"])
                key = "selfcheck_1gpu_vs_mgpu_max_action_diff"
                self.assertEqual(plan["summary"]["recorded/" + key], result[key])

    def test_probe_is_diagnostic_and_missing_controls_stay_null(self):
        plan, = importer.build_plans(PROBE)
        self.assertEqual(plan["config"]["role"], "diagnostic")
        self.assertNotIn("baseline", plan["config"])
        self.assertEqual(plan["series"], [])
        self.assertEqual(len(table_rows(plan, "oracle")), 49)
        self.assertEqual(len(table_rows(plan, "attention_kernels")), 4)
        first = next(r for r in table_rows(plan, "controls") if r["control"] == "online_ridge")
        self.assertEqual(first["iteration"], 0)
        self.assertIsNone(first["recall/45"])
        self.assertEqual(plan["summary"]["timings_ms/online_ridge/n"], 48)

    def test_draftscan_uses_medians_and_keeps_scan_once(self):
        result = json.loads(DRAFT.read_bytes())
        plans = importer.build_plans(DRAFT)
        self.assertEqual(len(plans), 13)
        self.assertEqual(sum("scan" in p["tables"] for p in plans), 1)
        for plan in plans:
            name = plan["config"]["variant"]
            record = result["plans"][name]
            if name == "full":
                self.assertEqual(len(table_rows(plan, "recall")), 25)
                self.assertEqual(len(table_rows(plan, "recall_by_iteration")), 750)
            self.assertEqual(plan["config"]["plan"]["verify_m"], record["verify_m"])
            self.assertEqual([r["task/full_objective"] for r in plan["series"]], record["full_objective"])
            self.assertAlmostEqual(plan["summary"]["derived/success_rate"], fmean(record["success"]))
            self.assertEqual(plan["summary"]["derived/speedup_vs_full"],
                             median(result["plans"]["full"]["latency_s"]) / median(record["latency_s"]))

    def test_missing_fields_are_not_filled_or_derived(self):
        result = self.minimal()
        result["variants"]["test"]["peak_mem_alloc_mb"] = 0.0
        result["variants"]["test"]["future_field"] = {"unknown": [1, 2]}
        plan = importer.build_plans(self.write(result))[0]
        self.assertEqual(plan["tables"]["tasks"]["columns"], ["task_index", "latency_s", "success"])
        self.assertEqual(plan["summary"], {"recorded/peak_mem_alloc_mb": 0.0})
        self.assertEqual(plan["config"]["benchmark"], {})
        self.assertEqual(json.loads(plan["source_bytes"]), result)

    def test_legacy_stale_or_invalid_metrics_are_rejected(self):
        for change in ({"latency_mean_s": True}, {"latency_mean_s": 99}, {"latency_median_s": 3},
                       {"success_rate": 1.0}, {"success_rate": -1}, {"peak_mem_alloc_mb": -1},
                       {"peak_mem_reserved_mb": False}):
            result = self.minimal()
            result["variants"]["test"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                importer.build_plans(self.write(result))
        result = self.minimal()
        result["variants"]["test"].update(latency_mean_s=None, peak_mem_alloc_mb=None)
        self.assertEqual(importer.build_plans(self.write(result))[0]["summary"], {})

    def test_planbench_checkpoint_and_inconsistent_aggregates_are_rejected(self):
        path = DATA / "mid2_seed99" / "results.json"
        for key in ("variants", "candidates_per_s", "per_cem_iter_median_ms", "mean_state_dist", "success_rate"):
            result = json.loads(path.read_bytes())
            variant = result["variants"]["official"]
            if key == "variants":
                result["variants"].pop("cache")
            elif key in ("mean_state_dist", "success_rate"):
                variant["eval_logs"][key] = 0
            else:
                variant[key] *= 2
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                importer.build_plans(self.write(result))

    def test_oom_scaling_rows_preserve_missing_values(self):
        result = self.minimal()
        result["scaling"] = [{"variant": "test", "K": 1, "median_ms": 2.0},
                             {"variant": "test", "K": 1024, "oom": True}]
        table = importer.build_plans(self.write(result))[0]["tables"]["scaling"]
        rows = [dict(zip(table["columns"], row)) for row in table["data"]]
        self.assertIsNone(rows[1]["median_ms"])
        self.assertIs(rows[1]["oom"], True)
        self.assertIsNone(rows[0]["oom"])

    def test_malformed_input_is_rejected(self):
        changes = [
            {"success": []}, {"success": [1]}, {"latency_s": "2.0"},
            {"latency_s": [-1]}, {"latency_s": [float("nan")]},
            {"latency_s": [float("inf")]}, {"variant": "wrong"},
            {"cem_loss_trace": [2.0]},
        ]
        for change in changes:
            with self.subTest(change=change):
                result = self.minimal()
                result["variants"]["test"].update(change)
                with self.assertRaises(ValueError):
                    importer.build_plans(self.write(result))
        for key, value in (("n_tasks", 2), ("n_tasks", True)):
            result = self.minimal()
            result["meta"][key] = value
            with self.assertRaises(ValueError):
                importer.build_plans(self.write(result))
        for result in ([], {}, {"meta": {}, "variants": {}},
                       {**self.minimal(), "profile_top_ops": {"test": [1]}},
                       {**self.minimal(), "scaling": [{}]}):
            with self.subTest(result=result), self.assertRaises(ValueError):
                importer.build_plans(self.write(result))

    def test_dry_run_needs_no_site_packages_and_deduplicates(self):
        result = subprocess.run(
            [sys.executable, "-S", str(ROOT / "bench/report/import_wandb.py"), "--dry-run",
             "--results", *map(str, RESULTS), "--results", str(RESULTS[0].parent)],
            capture_output=True, text=True, check=True,
        )
        payload = json.loads(result.stdout)
        self.assertEqual(len(payload["runs"]), 8)
        self.assertEqual(payload["project"], "hpml-wm-planning")
        for run in payload["runs"]:  # no absolute local path leaves the machine
            self.assertNotIn(str(ROOT), json.dumps(run))

    def test_mixed_dry_run_without_site_packages(self):
        paths = (RESULTS[0], MPC, MULTI, PROBE, DRAFT)
        result = subprocess.run(
            [sys.executable, "-B", "-S", str(ROOT / "bench/report/import_wandb.py"), "--dry-run",
             "--results", *[str(p.parent) for p in paths], "--results", *map(str, paths)],
            capture_output=True, text=True, check=True,
        )
        runs = json.loads(result.stdout)["runs"]
        self.assertEqual(len(runs), 4 + 6 + 2 + 1 + 13)
        self.assertEqual(len({p["id"] for p in runs}), len(runs))
        for plan in runs:
            self.assertNotIn("source_bytes", plan)
            self.assertFalse(any(key.startswith("train") for key in plan["summary"]))
            info = plan["config"]["import"]
            self.assertFalse(info["experiments_executed"])
            original = (ROOT / info["source_file"]).read_bytes()
            self.assertEqual(info["source_bytes_sha256"], hashlib.sha256(original).hexdigest())

    def test_extra_metadata_is_only_preserved_in_the_artifact(self):
        source = DATA / "spec_v2_compiled32" / "specplan_eval.json"
        result = json.loads(source.read_bytes())
        result["summary"]["full"]["unknown_loss"] = 1.0
        plan = importer.build_plans(self.write(result))[0]
        self.assertNotIn("recorded/unknown_loss", plan["summary"])
        self.assertEqual(json.loads(plan["source_bytes"]), result)
        self.assertNotEqual(plan["id"], importer.build_plans(source)[0]["id"])

    def test_rejects_ambiguous_directory_unknown_or_duplicate_json(self):
        with self.assertRaisesRegex(ValueError, "found 0"):
            importer.build_plans(self.path.parent)
        self.write(self.minimal())
        self.path.with_name("probe_phase0.json").write_bytes(PROBE.read_bytes())
        with self.assertRaisesRegex(ValueError, "found 2"):
            importer.build_plans(self.path.parent)
        self.path.write_text('{"meta":{},"variants":{"x":{},"x":{}}}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            importer.build_plans(self.path)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            importer.build_plans(self.write({"args": {}, "train_loss": [1.0]}))

    def test_rejects_partial_or_inconsistent_evaluations(self):
        source = DATA / "spec_mpc_official16" / "specplan_eval.json"
        for path, corrupt in (
            (source, lambda r: r.pop("summary")),
            (source, lambda r: r["runs"]["full"].clear()),
            (source, lambda r: r["runs"]["full"][0].update(seed=123)),
            (source, lambda r: r["runs"]["full"][0]["step_plan_s"].pop()),
            (source, lambda r: r["runs"]["full"][0]["success"].pop()),
            (source, lambda r: r["summary"]["full"].update(speedup_ci95=[1.2, 0.8])),
            (source, lambda r: r["summary"]["full"].update(speedup_ci95=[0.9, 1.1])),
            (source, lambda r: r["summary"]["full"].update(n_tasks_total=99)),
            (source, lambda r: r["summary"]["few150"].update(speedup_vs_base=1.0)),
            (MULTI, lambda r: r["2gpu"]["peak_mem_per_gpu_mb"].pop()),
            (MULTI, lambda r: r["2gpu"].update(success_rate=0.99)),
            (MULTI, lambda r: r.update(bounds=[[0, 150], [2, 300]])),
            (MULTI, lambda r: r.update(speedup_mgpu_vs_1gpu=2.0)),
            (PROBE, lambda r: r["cem_probe"]["svd_by_iter"].pop("0")),
            (DRAFT, lambda r: r["plans"].pop("few150")),
            (DRAFT, lambda r: r["plans"]["full"]["full_objective"].pop()),
            (DRAFT, lambda r: r["scan"]["ctx1"]["recall"]["45"]["by_iteration"].pop()),
        ):
            with self.subTest(path=path, corrupt=corrupt):
                result = json.loads(path.read_bytes())
                corrupt(result)
                with self.assertRaises(ValueError):
                    importer.build_plans(self.write(result))

    def test_step_order_must_preserve_episode_totals(self):
        # Reversing a seed preserves its sum, median and P95.
        for folder in ("mpc_final_3x200", "spec_v2_compiled32"):
            result = json.loads((DATA / folder / "specplan_eval.json").read_bytes())
            result["runs"]["full"][0]["step_plan_s"].reverse()
            with self.subTest(folder=folder), self.assertRaisesRegex(ValueError, "step/episode"):
                importer.build_plans(self.write(result))

    def test_validates_all_inputs_before_loading_sdk(self):
        bad = self.write({})
        with patch.dict(sys.modules, {"wandb": None}), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                importer.main(["--results", str(RESULTS[0]), str(bad), "--entity", "test"])
        self.assertEqual(error.exception.code, 2)

    def sdk(self):
        sdk = MagicMock()
        sdk.Table.MAX_ARTIFACT_ROWS = 200000
        sdk.runs_by_id = {}

        def init(**kwargs):
            run = sdk.runs_by_id.get(kwargs["id"])
            if run is None:
                run = MagicMock()
                run.config = {}
                run.summary = {}
                run.resumed = False
                run.step = 0
                sdk.runs_by_id[kwargs["id"]] = run
            else:
                run.resumed = True
            # Treat init arguments as writes even when resuming. A retry
            # must check the original run before setting its own metadata.
            run.config.update(copy.deepcopy(kwargs.get("config", {})))
            if "name" in kwargs:
                run.name = kwargs["name"]
            run.__enter__.return_value = run
            return run

        sdk.init.side_effect = init
        return sdk

    def test_upload_contract_and_repeated_import(self):
        sdk = self.sdk()
        plan = importer.build_plans(RESULTS[0])[0]
        snapshots = []
        sdk.Artifact.return_value.add_file.side_effect = lambda path, **kw: snapshots.append(Path(path).read_bytes())
        with contextlib.redirect_stdout(io.StringIO()):
            importer.upload_plan(plan, sdk, "team", "project")
            importer.upload_plan(plan, sdk, "team", "project")
        self.assertEqual(len(sdk.runs_by_id), 1)
        run = sdk.runs_by_id[plan["id"]]
        self.assertEqual(run.log.call_count, 1 + len(plan["series"]))  # tables, then the series
        run.log_artifact.assert_called_once()
        self.assertEqual(snapshots, [plan["source_bytes"]])
        self.assertTrue(run.summary["import/complete"])
        for key, value in plan["summary"].items():
            self.assertEqual(run.summary[key], value)
        args = sdk.init.call_args.kwargs
        self.assertEqual((args["resume"], args["mode"], args["job_type"]),
                         ("allow", "online", "historical-import"))
        self.assertTrue(sdk.Settings.call_args.kwargs["x_disable_machine_info"])
        task_args = sdk.Table.call_args_list[0].kwargs
        trace_column = task_args["columns"].index("cem_loss_trace")
        self.assertEqual(json.loads(task_args["data"][0][trace_column]),
                         plan["tables"]["tasks"]["data"][0][trace_column])

    def test_cli_respects_offline_and_disabled_modes(self):
        sdk = self.sdk()
        for mode in ("offline", "disabled", "dryrun"):
            with self.subTest(mode=mode), patch.dict(os.environ, {"WANDB_MODE": mode}), \
                 patch.dict(sys.modules, {"wandb": sdk}), contextlib.redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit):
                    importer.main(["--results", str(MULTI), "--entity", "team"])
                self.assertIn("WANDB_MODE", errors.getvalue())
                sdk.init.assert_not_called()

    @patch.dict(os.environ, {"WANDB_MODE": "online"})
    def test_oversized_table_stops_entire_batch_before_upload(self):
        sdk = self.sdk()
        sdk.Table.MAX_ARTIFACT_ROWS = 500  # Multi-GPU fits, the later MPC file does not.
        with patch.dict(sys.modules, {"wandb": sdk}), contextlib.redirect_stderr(io.StringIO()) as errors:
            code = importer.main(["--results", str(MULTI), str(MPC), "--entity", "team"])
        self.assertEqual(code, 1)
        self.assertIn("row limit", errors.getvalue())
        sdk.init.assert_not_called()

    def test_failed_upload_retries_same_run_without_completion_marker(self):
        sdk = self.sdk()
        plan = importer.build_plans(RESULTS[0])[0]
        # Establish the run, but fail while uploading the source artifact.
        run = sdk.init(id=plan["id"], config=plan["config"])
        run.log_artifact.return_value.wait.side_effect = RuntimeError("upload failed")
        with self.assertRaisesRegex(RuntimeError, "upload failed"):
            importer.upload_plan(plan, sdk, "team", "project")
        self.assertNotIn("import/complete", run.summary)
        run.log_artifact.return_value.wait.side_effect = None
        with contextlib.redirect_stdout(io.StringIO()):
            importer.upload_plan(plan, sdk, "team", "project")
        self.assertEqual(len(sdk.runs_by_id), 1)
        self.assertTrue(run.summary["import/complete"])

    def test_reformatted_copy_cannot_replace_original_provenance(self):
        original = importer.build_plans(MULTI)[0]
        copy_plan = importer.build_plans(self.write(json.loads(MULTI.read_bytes())))[0]
        self.assertEqual(original["id"], copy_plan["id"])
        self.assertNotEqual(original["source_bytes"], copy_plan["source_bytes"])
        sdk = self.sdk()
        with contextlib.redirect_stdout(io.StringIO()):
            importer.upload_plan(original, sdk, "team", "project")
            importer.upload_plan(copy_plan, sdk, "team", "project")
        run = sdk.runs_by_id[original["id"]]
        self.assertEqual(run.name, original["name"])
        self.assertEqual(run.config, original["config"])
        run.log_artifact.assert_called_once()
        self.assertEqual(run.log.call_count, 1 + len(original["series"]))

        # If the first attempt died before history, retrying different bytes
        # would leave the stored SHA-256 pointing at the wrong artifact.
        unfinished = self.sdk()
        run = unfinished.init(id=original["id"], config=original["config"])
        with self.assertRaisesRegex(ValueError, "source bytes changed"):
            importer.upload_plan(copy_plan, unfinished, "team", "project")
        run.log_artifact.assert_not_called()

    def test_new_artifact_bytes_and_custom_axes(self):
        for path in (MPC, MULTI, PROBE, DRAFT):
            sdk = self.sdk()
            plan = importer.build_plans(path)[0]
            snapshots = []

            def snapshot(src, name):
                snapshots.append((name, Path(src).read_bytes()))

            sdk.Artifact.return_value.add_file.side_effect = snapshot
            with contextlib.redirect_stdout(io.StringIO()):
                importer.upload_plan(plan, sdk, "team", "project")
                importer.upload_plan(plan, sdk, "team", "project")
            self.assertEqual(snapshots, [(path.name, path.read_bytes())])
            run = sdk.runs_by_id[plan["id"]]
            self.assertEqual(run.log.call_count, 1 + len(plan["series"]))
            axes = {c.args[0]: c.kwargs["step_metric"] for c in run.define_metric.call_args_list}
            self.assertEqual(axes, {f"{key}/*": value for key, value in plan["axes"].items()})

    def test_partial_history_and_collision_do_not_append(self):
        plan = importer.build_plans(MULTI)[0]
        sdk = self.sdk()
        run = sdk.init(id=plan["id"], config=plan["config"])
        run.step = 2
        with self.assertRaisesRegex(ValueError, "partial history"):
            importer.upload_plan(plan, sdk, "team", "project")
        run.summary["import/complete"] = True
        run.config["variant"] = "wrong"
        with self.assertRaisesRegex(ValueError, "collision"):
            importer.upload_plan(plan, sdk, "team", "project")
        run.log.assert_not_called()
        run.log_artifact.assert_not_called()


if __name__ == "__main__":
    unittest.main()
