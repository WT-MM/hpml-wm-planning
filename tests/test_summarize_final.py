"""Check the final report tables against the recorded PushT measurements."""

import contextlib
import csv
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import fmean, median
from unittest.mock import patch

from bench.report import summarize_final as final


def raw(folder, filename):
    return json.loads((final.RESULTS / folder / filename).read_bytes())


def rows(outputs, name):
    return list(csv.DictReader(io.StringIO(outputs[name + ".csv"])))


class FinalTablesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = final.build_tables(final.RESULTS)

    def test_standard_library_cli_is_repeatable_from_another_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "report"
            for _ in range(2):
                subprocess.run([sys.executable, "-B", "-S", final.__file__, "--output-dir", str(out)],
                               cwd=temp, check=True, capture_output=True)
                self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()},
                                 {name: text.encode("utf-8") for name, text in self.tables.items()})
        self.assertIn("baseline mean planning time / method mean planning time", self.tables["summary.md"])

    def test_planbench_uses_local_mean_ratios_and_preserves_process(self):
        for slug, folder, baseline, count in (("systems", "mid2_all", "official", 8),
                                             ("unmasked", "sys_unmasked_seed99", "fp16_reuse", 3)):
            doc = raw(folder, "results.json")
            variants = doc["variants"]
            records = rows(self.tables, slug)
            self.assertEqual(len(records), count)
            for row in records:
                v = variants[row["method"]]
                self.assertEqual(row["baseline"], baseline)
                self.assertAlmostEqual(float(row["speedup"]),
                                       fmean(variants[baseline]["latency_s"]) / fmean(v["latency_s"]))
                self.assertEqual(float(row["plan_median_s"]), median(v["latency_s"]))
                self.assertEqual(float(row["mean_final_state_dist"]), v["eval_logs"]["mean_state_dist"])
                self.assertEqual(float(row["candidates_per_s"]), v["candidates_per_s"])
                if slug == "systems":
                    self.assertEqual(row["process"], v.get("from_run", doc["meta"]["merged"]["main_run"]))
                if row["method"].endswith("_compile"):
                    self.assertEqual(float(row["first_rollout_s"]), doc["selfcheck"][row["method"]]["first_rollout_s"])
            self.assertEqual(records[0]["speedup_ci95_low"], "")

    def test_gpu_comparisons_use_separate_baselines_and_per_device_peaks(self):
        records = rows(self.tables, "multigpu")
        self.assertEqual(len(records), 4)
        for folder in ("sys_2gpu_eager", "sys_2gpu_compile"):
            doc = raw(folder, "multigpu.json")
            single, multi = [r for r in records if r["variant"] == doc["variant"]]
            self.assertEqual(single["speedup"], "")
            self.assertEqual(multi["baseline"], "1gpu")
            self.assertEqual(float(multi["speedup"]), doc["speedup_mgpu_vs_1gpu"])
            self.assertAlmostEqual(float(multi["speedup"]),
                                   fmean(doc["1gpu"]["latency_s"]) / fmean(doc["2gpu"]["latency_s"]))
            for row in (single, multi):
                v = doc[row["method"]]
                self.assertEqual([float(row[f"peak_alloc_gpu{i}_mib"]) for i in range(2)], v["peak_mem_per_gpu_mb"])
                self.assertIn("candidates_per_s", row["calculated_fields"])
                self.assertEqual(float(row["success_rate"]), v["success_rate"])

    def test_compiled_and_mpc_protocols_keep_measured_intervals_and_units(self):
        for slug, folder, n, methods in (("specplan32", "spec_v2_compiled32", 32, 7),
                                        ("mpc", "mpc_final_3x200", 600, 6)):
            doc = raw(folder, "specplan_eval.json")
            records = rows(self.tables, slug)
            self.assertEqual(len(records), methods)
            self.assertEqual([r["method"] for r in records], doc["args"]["methods"].split(","))
            for row in records:
                data = doc["runs"][row["method"]]
                stats = doc["summary"][row["method"]]
                self.assertEqual(row["baseline"], "full")
                self.assertEqual(row["seeds"], doc["args"]["seeds"])
                self.assertEqual(int(row["episodes"]), n)
                self.assertEqual(int(row["step_count"]), sum(len(s["step_plan_s"]) for s in data))
                self.assertEqual(float(row["episode_median_s"]), median(t for s in data for t in s["episode_plan_s"]))
                self.assertEqual(float(row["step_median_s"]), median(t for s in data for t in s["step_plan_s"]))
                self.assertEqual(float(row["peak_alloc_mib"]), max(s["peak_mem_alloc_mb"] for s in data))
                self.assertEqual(float(row["full_evals_per_s"]), stats["candidates_per_s"])
                self.assertEqual(float(row["speedup"]), stats["speedup_vs_base"])
                self.assertEqual(row["ci_source"], "recorded")
                self.assertEqual([float(row["speedup_ci95_" + k]) for k in ("low", "high")], stats["speedup_ci95"])

    def test_mismatches_are_rejected(self):
        doc = raw("mid2_all", "results.json")
        doc["variants"]["cache"]["candidates_per_s"] *= 2
        with self.assertRaisesRegex(ValueError, "candidates_per_s"):
            final.planbench(doc, "official")
        doc = raw("sys_unmasked_seed99", "results.json")
        doc["variants"]["fp16_reuse"]["eval_logs"]["mean_state_dist"] *= 2
        with self.assertRaisesRegex(ValueError, "mean_state_dist"):
            final.planbench(doc, "fp16_reuse")
        with self.assertRaisesRegex(ValueError, "compilation mode"):
            final.multigpu(raw("sys_2gpu_eager", "multigpu.json"), compiled=True)
        doc = raw("spec_v2_compiled32", "specplan_eval.json")
        with self.assertRaisesRegex(ValueError, "protocol"):
            final.speculative(doc, closed_loop=True)
        for changed in ({"seeds": "100"}, {"task_source": "val"}, {"goal_H": 10}, {"n_taken": 2}):
            with self.subTest(changed=changed), patch.dict(doc["args"], changed), \
                 self.assertRaisesRegex(ValueError, "protocol"):
                final.speculative(doc, closed_loop=False)
        with patch.dict(doc["args"], {"methods": "full,few150"}), self.assertRaisesRegex(ValueError, "comparison"):
            final.speculative(doc, closed_loop=False)
        doc["summary"]["full"]["success_rate"] = 0
        with self.assertRaisesRegex(ValueError, "success_rate"):
            final.speculative(doc, closed_loop=False)

    def test_cli_protects_sources_and_validates_last_input_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "results"
            for _, _, source in final.SOURCES:
                target = root / source
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((final.RESULTS / source).read_bytes())
            out = Path(temp) / "report"
            with patch.object(final, "RESULTS", root.resolve()), contextlib.redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit):
                    final.main(["--output-dir", str(root / "mid2_all")])
                self.assertIn("outside the recorded results", errors.getvalue())
                last = root / "mpc_final_3x200" / "specplan_eval.json"
                data = json.loads(last.read_bytes())
                data["summary"]["full"]["peak_mem_alloc_mb"] *= 2
                last.write_text(json.dumps(data))
                with self.assertRaises(SystemExit):
                    final.main(["--output-dir", str(out)])
                self.assertIn("peak_mem_alloc_mb", errors.getvalue())
                self.assertFalse(out.exists())

    def test_cli_does_not_overwrite_links_or_write_partial_tables(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stderr(io.StringIO()) as errors:
            root = Path(temp)
            original = root / "original"
            original.write_bytes(b"preserve")
            for kind in ("symlink", "hardlink"):
                out = root / kind
                out.mkdir()
                if kind == "symlink":
                    (out / "mpc.csv").symlink_to(original)
                else:
                    os.link(original, out / "mpc.csv")
                with self.subTest(kind=kind), self.assertRaises(SystemExit):
                    final.main(["--output-dir", str(out)])
                self.assertEqual(original.read_bytes(), b"preserve")
                self.assertFalse((out / "summary.md").exists())
            self.assertIn("refusing to overwrite", errors.getvalue())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "optional NumPy bootstrap")
    def test_paired_bootstrap_is_deterministic_and_detects_stale_intervals(self):
        outputs = final.build_tables(final.RESULTS, bootstrap=True)
        self.assertEqual(final.build_tables(final.RESULTS, bootstrap=True), outputs)
        published = final.RESULTS.parent / "docs" / "tables"
        for name, body in outputs.items():
            self.assertEqual((published / name).read_bytes(), body.encode(), name)
        for slug in ("specplan32", "mpc"):
            self.assertEqual(outputs[slug + ".csv"], self.tables[slug + ".csv"])
        for slug in ("systems", "unmasked", "multigpu"):
            for row in rows(outputs, slug):
                if row["speedup"]:
                    self.assertEqual(row["ci_source"], "calculated")
                    self.assertLessEqual(float(row["speedup_ci95_low"]), float(row["speedup_ci95_high"]))
        doc = raw("spec_v2_compiled32", "specplan_eval.json")
        _, records, times = final.speculative(doc, closed_loop=False)
        records[0]["speedup_ci95_low"] *= 0.9
        with self.assertRaisesRegex(ValueError, "speedup_ci95_low"):
            final.bootstrap_intervals(records, times)


if __name__ == "__main__":
    unittest.main()
