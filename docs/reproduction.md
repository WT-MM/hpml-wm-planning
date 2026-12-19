# Reproduction and asset checklist

## Saved-data analysis on a Mac

From the repository root, activate a Python 3.12 environment with
`requirements-local.txt`, then run:

```bash
python -m unittest discover -s tests -v
python bench/summarize_final.py --output-dir docs/final_tables --bootstrap
python bench/final_results.py --out-dir docs/generated --plot
python tools/build_results_demo.py
```

This validates recorded results and generates the table, CSV, figure and offline
walkthrough. It does not run the world model or establish GPU performance.
The optional W&B SDK test additionally needs the exact SDK in
`requirements-wandb.txt` and `HPML_WANDB_SDK_TEST=1`. Its transport is offline.

## Fresh NVIDIA GPU evaluation

Use the historical environment in `results/env_freeze.txt` as the version reference.
`requirements.txt` pins recorded package versions where available. Install the
matching CUDA build explicitly. The historical `accelerate` version is unknown;
the requirements file uses the upstream compatibility pin, `accelerate==0.26.1`,
which is not a verified historical-environment version.
For the earlier systems runs, see [systems_benchmarks.md](systems_benchmarks.md).
The local Mac requirements are deliberately separate.

Set two separate paths (avoid embedding machine-specific paths in committed code):

```bash
export HPML_REPO=/absolute/path/to/hpml-wm-planning
export HPML_W=/absolute/path/to/experiment-assets
export DATASET_DIR="$HPML_W/data"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export SDL_VIDEODRIVER=dummy
```

Required assets:

| Location under `$HPML_W` | Source / status |
|---|---|
| `dino_wm/` | Official repository at `0a9492fa12044b852ae9e001cc74604b79c8bb0c` |
| `ckpt/outputs/pusht/hydra.yaml` | Released checkpoint archive, [DINO-WM OSF](https://osf.io/bmw48/) |
| `ckpt/outputs/pusht/checkpoints/model_latest.pth` | Same released archive |
| `data/pusht_noise/` | Released `pusht_noise.zip` |
| `runs/train_refg_v2_mse/best.pt` | Team-trained Ref G checkpoint; absent from repository |
| `runs/train_norefg_v2_mse/best.pt` | Team-trained NoRef G checkpoint; absent from repository |

DINOv2 code/cache must also be available for deserializing the released model.
Use trusted project checkpoints: the historical loader uses `weights_only=False`.
The [team's current report](https://www.overleaf.com/project/6b2417c29ab61d41147ef068)
states that the original November 27 training checkpoints were not retained. It
identifies December 17 retraining runs `retrain-refg-v2` and `retrain-norefg-v2`
and model artifacts `refg-v2-retrain` and `norefg-v2-retrain` on the dashboard.
Those run names were observed in the dashboard; their model contents and hashes
have not been downloaded or independently verified in this integration.

For a fresh run, obtain the chosen artifacts and checksums from the experiment
owner, and record their training commands and shard manifests. Label results
from retrained weights as a new experiment. The report's claimed matching
per-task success on a 32-task check is not proof of identical weights or of
reproducing the historical 600-task final evaluation.
The collector/trainer sources are included, but their defaults are not proof of
how the historical v2 weights were produced. Retraining with guessed defaults
would create a new model, not reproduce the saved one.

Check assets and CUDA before starting:

```bash
python - <<'PY'
import os, pathlib, subprocess, torch
w = pathlib.Path(os.environ['HPML_W'])
for rel in ['dino_wm', 'ckpt/outputs/pusht/hydra.yaml',
            'ckpt/outputs/pusht/checkpoints/model_latest.pth', 'data/pusht_noise',
            'runs/train_refg_v2_mse/best.pt', 'runs/train_norefg_v2_mse/best.pt']:
    assert (w / rel).exists(), f'Missing: {w / rel}'
assert torch.cuda.is_available(), 'This evaluation requires CUDA'
assert subprocess.check_output(['git', '-C', str(w/'dino_wm'), 'rev-parse', 'HEAD'], text=True).strip() == '0a9492fa12044b852ae9e001cc74604b79c8bb0c'
print(torch.__version__, torch.cuda.get_device_name(0))
PY
```

For a small **functional** smoke run, use the same command below but change
`--seeds 99,100,101 --n-tasks 200` to `--seeds 99 --n-tasks 2`, and choose a
separate output folder. Keep model dimensions and horizon unchanged so weights fit.
A two-task smoke run is not a new performance claim.

Exact recorded final configuration, with a new output directory:

```bash
cd "$HPML_W/dino_wm"
python "$HPML_REPO/bench/specplan_eval.py" \
  --out "$HPML_W/runs/final_reproduction" \
  --methods 'full,few150,online:k1000:m60,norefg:m60,refg:m60,hybrid:k1000:m90-45' \
  --refg-ckpt "$HPML_W/runs/train_refg_v2_mse/best.pt" \
  --norefg-ckpt "$HPML_W/runs/train_norefg_v2_mse/best.pt" \
  --base-variant fp16_reuse_compile --unmasked \
  --task-source val+heldout --heldout-n 500 \
  --seeds 99,100,101 --n-tasks 200 \
  --goal-H 10 --horizon 5 --n-taken 5 --mpc-steps 2 \
  --warm-start --early-stop --num-samples 300 --topk 30 --opt-steps 30 \
  --warmup 1 --ridge-hist 2 --ridge-lam 0.01 \
  --model-name pusht --model-epoch latest --device cuda:0
```

The historical run did not pass `--eval-mode`. Match that setting when reproducing,
and treat a forced-eval run as a separate experiment. Keep the GPU exclusive and
record its identity, software versions, command and checkpoint hashes for the rerun.
Do not overwrite the historical `results/` files.

## Regenerate the historical figures

The existing plotting script accepts the following source files:

```bash
python bench/plot_specplan.py \
  --probe-json results/probe0_seed99/probe_phase0.json \
  --eval-v1 results/spec_h5_all32_clean/specplan_eval.json \
  --eval-v2 results/spec_h5_v2_32/specplan_eval.json \
  --mpc-final results/mpc_final_3x200/specplan_eval.json \
  --out-dir artifacts/historical-figures
```

These are historical figures with historical captions. The final deck uses the
audited table and revised wording in `docs/final_results.md`, including the
success decrease and task-sampling limitations.
