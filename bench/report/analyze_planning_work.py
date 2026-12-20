"""Audit candidate-work counts; no GPU, simulator, or trained checkpoint needed.

Runs the real planner control flow on tiny synthetic CPU models, then checks
all stored final-MPC counters against the parsed method budgets. Synthetic
outcomes and runtimes are never presented as PushT quality or GPU performance.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bench.planner import specplan_eval as evaluator
from bench.planner import specplan_models as models
from bench.planner import mpc_utils

class TinyWorldModel:
    """Deterministic linear terminal features, with actual rollout batch counts."""
    def __init__(self):
        self.proj = torch.randn(50, 18) * 0.1
        self.rollout_batches = []

    def encode_obs(self, obs):
        return {'visual': torch.zeros(1, 1, 4, 4), 'proprio': torch.zeros(1, 1, 2)}

    def rollout(self, obs, actions):
        self.rollout_batches.append(len(actions))
        values = actions.flatten(1) @ self.proj
        return {'visual': values[:, :16].reshape(-1, 1, 4, 4),
                'proprio': values[:, 16:].reshape(-1, 1, 2)}, None


def expected_budget(parsed, args):
    kind = parsed['kind']
    count = parsed['N'] if parsed['N'] is not None else args.num_samples
    if kind in ('full', 'few'):
        return count * args.opt_steps
    if parsed['m'] is None:
        return args.opt_steps if kind in ('refg', 'hybrid') else 0
    m = parsed['m']
    if kind == 'online':
        return min(count, args.num_samples) + (args.opt_steps - 1) * (1 + min(m, count - 1))
    schedule = [parsed['m_sched'][0] if i < args.opt_steps // 3 else parsed['m_sched'][1]
                for i in range(args.opt_steps)] if parsed['m_sched'] else [m] * args.opt_steps
    if kind == 'norefg':
        return sum(min(v, count) for v in schedule)
    return sum(1 + min(v, count - 1) for v in schedule)


def cpu_check(method):
    wm = TinyWorldModel()
    args = SimpleNamespace(horizon=5, num_samples=300, topk=30, opt_steps=30,
                           ridge_hist=2, ridge_lam=0.01)
    parsed = evaluator.parse_method(method)
    state = {'wm': wm, 'action_dim': 10}
    variant = SimpleNamespace(cache=True, z_cache={}, new_plan=lambda: None)
    refg = models.RefBasisG(d_v=4, d_p=2, d_a=50, grid=2, rank=2, hidden=8, n_blocks=1).eval()
    norefg = models.NoRefBasisG(d_v=4, d_p=2, d_a=50, grid=2, rank=2, hidden=8, n_blocks=1).eval()
    with torch.no_grad():
        plan, objective, count = evaluator.plan_one_step(
            state, variant, {'visual': torch.zeros(1, 1, 1)}, {}, torch.zeros(18),
            parsed, {'refg': refg, 'norefg': norefg}, args,
            torch.device('cpu'), noise_seed=99)
    expected = expected_budget(parsed, args)
    assert count == expected, (method, count, expected)
    assert sum(wm.rollout_batches) == count + 1, (method, wm.rollout_batches)
    assert torch.isfinite(plan).all() and np.isfinite(objective)
    if method == 'hybrid:k1000:m90-45':
        assert wm.rollout_batches == ([1, 90] * 10 + [1, 45] * 20 + [1])
    return {'method': method, 'cem_candidate_evaluations': count,
            'including_final_mean_check': sum(wm.rollout_batches), 'passed': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=REPO / 'docs/audit/planning_work.json',
                        help='JSON output path (default: docs/audit/planning_work.json)')
    options = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(41)
    cpu = [cpu_check(m) for m in ['full', 'few150', 'online:k1000:m60', 'norefg:m60',
                                  'refg:m60', 'hybrid:k1000:m60', 'hybrid:k1000:m90-45']]
    source = REPO / 'results/mpc_final_3x200/specplan_eval.json'
    raw = json.loads(source.read_text())
    args = SimpleNamespace(**raw['args'])
    summary = mpc_utils.aggregate_mpc_results(raw['runs'], base_name='full')
    rows = []
    for name, runs in raw['runs'].items():
        expected = expected_budget(evaluator.parse_method(name), args)
        calls = 0
        total = 0
        times = []
        for run in runs:
            n = len(run['step_plan_s'])
            assert run['total_candidates'] == n * expected, (name, run['seed'])
            assert len(run['episode_plan_s']) == 200
            assert np.isclose(sum(run['step_plan_s']), sum(run['episode_plan_s']), rtol=1e-12)
            calls += n
            total += run['total_candidates']
            times.extend(run['step_plan_s'])
        assert np.isclose(summary[name]['episode_mean_s'], raw['summary'][name]['episode_mean_s'])
        rows.append({'method': name, 'planning_calls': calls,
                     'total_candidate_evaluations': total, 'candidate_evaluations_per_call': total / calls,
                     'mean_planning_call_s': float(np.mean(times)),
                     'candidate_evaluations_per_second': total / sum(times),
                     'episode_mean_s': summary[name]['episode_mean_s'],
                     'success_rate': summary[name]['success_rate']})
    by_name = {r['method']: r for r in rows}
    full, hybrid = by_name['full'], by_name['hybrid:k1000:m90-45']
    result = {
        'source': 'results/mpc_final_3x200/specplan_eval.json',
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'synthetic_cpu_checks': cpu,
        'recorded_result_counter_checks': sum(len(runs) for runs in raw['runs'].values()),
        'methods': rows,
        'reduction_in_candidates_per_call_pct': 100 * (1 - hybrid['candidate_evaluations_per_call'] / full['candidate_evaluations_per_call']),
        'mean_call_speedup': full['mean_planning_call_s'] / hybrid['mean_planning_call_s'],
        'mean_episode_speedup': full['episode_mean_s'] / hybrid['episode_mean_s'],
        'claim_boundary': 'New CPU accounting checks and analysis of recorded GPU results. No new GPU benchmark, simulator evaluation or trained checkpoint quality check.',
        'counter_scope': 'Full-model candidate evaluations inside CEM, including reference candidates. Excludes the final mean-plan diagnostic, observation encoding, draft scoring, and simulator steps.'
    }
    out = options.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(f'Passed {len(cpu)} synthetic CPU cases and {result["recorded_result_counter_checks"]} saved counter checks.')
    print(f'Full CEM: {full["candidate_evaluations_per_call"]:,.0f} evaluations per plan; '
          f'hybrid: {hybrid["candidate_evaluations_per_call"]:,.0f}.')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
