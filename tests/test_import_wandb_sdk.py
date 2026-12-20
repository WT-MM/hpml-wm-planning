"""Opt-in serialization test against the pinned SDK, with no authentication/upload."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.report import import_wandb as importer


RESULTS = Path(__file__).resolve().parents[1] / "results"


@unittest.skipUnless(os.environ.get("HPML_WANDB_SDK_TEST") == "1", "opt-in W&B SDK test")
class WandbSDKTests(unittest.TestCase):
    def serialize_offline(self, plans):
        with tempfile.TemporaryDirectory(prefix="hpml-wandb-sdk-") as temp, patch.dict(os.environ, {
            "WANDB_MODE": "offline",
            "WANDB_CACHE_DIR": str(Path(temp) / "cache"),
            "WANDB_CONFIG_DIR": str(Path(temp) / "config"),
            "WANDB_DATA_DIR": str(Path(temp) / "data"),
            "WANDB_ERROR_REPORTING": "false",
        }):
            import wandb

            self.assertEqual(wandb.__version__, "0.31.2")
            importer.check_table_limits(plans, wandb)
            real_init = wandb.init
            seen = {}
            expected_by_id = {plan["id"]: plan for plan in plans}

            @contextlib.contextmanager
            def offline_init(**kwargs):
                # Override transport only: exercise the actual Settings, Config,
                # Summary, Table and Artifact serialization used by upload_plan.
                kwargs.update(mode="offline", resume=None, dir=temp)
                with real_init(**kwargs) as run:
                    self.assertTrue(run.offline)
                    seen[run.id] = Path(run.dir)
                    expected = expected_by_id[run.id]
                    yield run
                    # Inspect the SDK's own state before the run is closed.
                    self.assertEqual(run.name, expected["name"])
                    self.assertEqual(run.step, int(bool(expected["tables"])) + len(expected["series"]))
                    self.assertTrue(run.summary.get("import/complete"))
                    for key, value in expected["config"].items():
                        self.assertEqual(run.config[key], value, (run.id, key))
                    for key, value in expected["summary"].items():
                        self.assertEqual(run.summary.get(key), value, (run.id, key))

            try:
                # Offline artifacts have no remote upload to wait for.
                with patch.object(wandb, "init", side_effect=offline_init), \
                     patch.object(wandb.Artifact, "wait", return_value=None), \
                     contextlib.redirect_stdout(io.StringIO()):
                    for plan in plans:
                        importer.upload_plan(plan, wandb, "local-validation", "hpml-import-test")
                self.assertEqual(len(seen), len(plans))
                for plan in plans:
                    files = list(seen[plan["id"]].rglob("*.table.json"))
                    self.assertEqual(len(files), len(plan["tables"]))
                    for name, expected in plan["tables"].items():
                        with self.subTest(run=plan["name"], table=name):
                            path, = [p for p in files if p.name.startswith(f"{name}_0_")]
                            table = json.loads(path.read_text())
                            self.assertEqual(table["columns"], expected["columns"])
                            data = [[importer.canonical_json(x) if isinstance(x, (list, dict)) else x for x in row]
                                    for row in expected["data"]]
                            self.assertEqual(table["data"], data)
            finally:
                wandb.teardown()

    def test_all_existing_results_serialize_offline(self):
        plans = importer.collect_plans([RESULTS / "mid_seed99", RESULTS / "smoke", RESULTS / "mid2_all"])
        self.assertEqual(len(plans), 16)
        self.assertEqual(sum(len(p["tables"]["tasks"]["data"]) for p in plans), 200)
        self.assertEqual(plans[-1]["config"]["benchmark"]["variant_options"]["official"], {})
        self.serialize_offline(plans)

    def test_new_formats_serialize_offline(self):
        plans = importer.build_plans(RESULTS / "mpc_final_3x200")
        self.assertEqual(len(plans), 6)
        for folder, variants in (
            ("sys_2gpu_compile", ("1gpu", "2gpu")),
            ("probe0_seed99", ("phase0",)),
            ("draft1", ("full", "dv:tok0.25:m45")),
        ):
            by_name = {p["config"]["variant"]: p for p in importer.build_plans(RESULTS / folder)}
            plans.extend(by_name[name] for name in variants)
        self.serialize_offline(plans)


if __name__ == "__main__":
    unittest.main()
