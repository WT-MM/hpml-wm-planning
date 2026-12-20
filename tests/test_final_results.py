import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.report.final_results import audit_results
from bench.planner.mpc_utils import aggregate_mpc_results


def example():
    runs = {}
    for name, lat, success in [("full", [2., 4.], [True, True]), ("fast", [1., 2.], [True, False])]:
        runs[name] = [dict(seed=seed, episode_plan_s=lat, step_plan_s=lat,
                           success=success, final_state_dist=[1., 3.], final_obj=[.1, .2],
                           peak_mem_alloc_mb=1024., total_candidates=20) for seed in [99, 100]]
    return {"args": {"seeds": "99,100", "n_tasks": 2, "mpc_steps": 1}, "runs": runs,
            "summary": aggregate_mpc_results(runs, "full")}


class FinalResultAuditTests(unittest.TestCase):
    def test_speedup_and_quality_are_separate(self):
        summary, details = audit_results(example())
        self.assertEqual(summary["fast"]["speedup_vs_base"], 2.)
        self.assertEqual(details["fast"]["success_delta_pp"], -50.)
        self.assertEqual(details["fast"]["losses_vs_full"], 2)

    def test_reordered_seeds_cannot_silently_pair(self):
        data = example()
        data["runs"]["fast"].reverse()
        with self.assertRaisesRegex(ValueError, "seed order"):
            audit_results(data)

    def test_truncated_or_nonfinite_run_is_rejected(self):
        for value in ([1.], [1., float("nan")]):
            data = example()
            data["runs"]["fast"][0]["episode_plan_s"] = value
            with self.assertRaises(ValueError):
                audit_results(data)

    def test_inconsistent_totals_are_rejected(self):
        data = example()
        data["runs"]["fast"][0]["step_plan_s"] = [1., 3.]
        with self.assertRaisesRegex(ValueError, "totals disagree"):
            audit_results(data)

    def test_edited_summary_is_rejected(self):
        data = example()
        data["summary"]["fast"]["success_rate"] = 1.
        with self.assertRaisesRegex(ValueError, "summary mismatch"):
            audit_results(data)
