# Final packaging integration — December 17, 2026

The integration branch incorporates upstream `main` at `13cb508`, the existing
PR #6 head `4ff91b8`, and Rebecca Yu's PR #8 at `7940246`. Original commits and
authorship are retained. The README conflict was resolved to preserve the final
MPC result and its quality tradeoff while adding all five W&B formats and the
six-panel table exporter. Historical experiment files are unchanged.

The earlier systems benchmark and full tracking instructions now live in
[systems_benchmarks.md](systems_benchmarks.md) and
[experiment_tracking.md](experiment_tracking.md). The final GPU command has one
canonical home in [reproduction.md](reproduction.md).

## Current validation

- 57 non-SDK unit tests passed (59 discovered, two SDK tests opt-in).
- Both opt-in tests passed separately against W&B 0.31.2 using offline transport.
  The sandbox prevented its local service from starting; the successful run used
  the same tests outside the sandbox. No dashboard upload occurred.
- Standard-library table export and NumPy/bootstrap regeneration succeeded.
- Both MPC exporters agree on time, speedup, success and memory for all six methods.
- Final comparison import dry run validated 28 unique runs from six source files.
- The original saved-result auditor passed, and the comparison figure and offline
  demo regenerated without changing their tracked contents.
- Python compilation, documentation file links and demo JavaScript checks passed.
  The demo check uses a DOM stub, not a browser visual test.
- The public dashboard's full and hybrid runs were checked against saved metrics;
  both are finished historical imports by Rebecca Yu.

No fresh GPU benchmark or simulator execution was performed. Missing historical
model assets, final team documents and portal access are recorded in the
[submission checklist](submission_checklist.md). The local PPTX remains an earlier
handoff; the newer shared presentation has not been overwritten.

---

# December 16 preparation record

Prepared on 2026-12-16 on branch `ethan/final-integration`, from
`WT-MM/hpml-wm-planning` main at `783f072b708eeea2689341947d03e3f61950ea42`.
This is a local reviewable handoff. It does not merge remote PRs, upload results,
or change the shared slide deck. Presenter assignments remain a team decision.

## Integrated team branches

The four remote branches were merged locally without conflicts, preserving their
original authorship and commits:

| PR | Branch | Inspected head |
|---|---|---|
| #3 | `feat/mpc-eval` | `74257677680f1eee53fb37d6b34e60a351ee0eef` |
| #4 | `feat/systems-unmasked-2gpu` | `331bbe30f8e58bca0c71b996009778fc22ddb215` |
| #2 | `feat/phase0-probe` | `535556baf8263366eafeb317d322b58a4e16ab61` |
| #5 | `feat/specplan-refg` | `2b52ab4f96d3d08956a21204da66b3bb1c23e17b` |

The local merge tip before integration edits was `7abd399`. Remote PR status is
not implied by these local merges.

## Added in this integration

- Consolidated the duplicated unmasked attention factories in `probe_phase0`
  and `specplan_eval` onto `planbench.UnmaskedReusePredict`.
- Added CPU numerical checks for masked/unmasked attention agreement, reference
  anchoring, low-rank scoring and loss gradients.
- Added a saved-result auditor with failure tests for ordering, truncation,
  nonfinite measurements, timing inconsistency and edited summaries.
- Rebuilt the README, final results narrative and reproduction instructions.
  The final result is 4.80× speedup with a 4.5 percentage-point success decrease.
  Earlier and final workloads remain separate.
- Generated a 10-slide editable final deck, native speaker notes and the matching
  [Markdown notes](speaker_notes.md). The midpoint deck remains unchanged.
- Added an offline [results walkthrough](results_demo.html) and
  [demonstration instructions](demo.md). It displays recorded data, not live MPC.

The historical experiments and measurements are team work already present in the
merged branches. This integration adds consolidation, validation, documentation
and presentation materials; it does not claim authorship of those experiments.

## Validation performed

Local environment: macOS, Python 3.12.16, NumPy 1.26.4, PyTorch 2.15.0,
Matplotlib 3.11.2. CPU was used for numerical tests.

- `python -m unittest discover -s tests -v`: **32 tests, 31 passed, 1 skipped**.
  The skipped test is the opt-in W&B SDK serialization test; SDK-free importer
  tests passed.
- `python bench/final_results.py`: all raw arrays and stored summary metrics
  agree; declared seed order, task counts and time totals pass. Explicit task
  identities cannot be independently checked because the saved file lacks IDs.
- `python -m compileall -q bench tools` and `git diff --check`: passed.
- Offline demo JavaScript: default Hybrid view and all six selections passed a
  minimal DOM harness. Browser visual testing is unverified: the browser policy
  disallowed the local-file URL. No claim of a tested live planner demo is made.
- Presentation: package integrity, layout/font rules, native table/chart presence,
  embedded chart data and first-party re-import passed. All 10 rendered slides
  were visually reviewed. Native PowerPoint application behavior is unverified.

The local validation receipt and render previews are under ignored `.build/`.
Generated metrics are tracked under `docs/generated/` and include the original
result file's SHA-256. CUDA performance and simulator execution were **not rerun**.
The trained draft checkpoints and training manifests are absent; see
[reproduction.md](reproduction.md) for the remaining assets and commands.

## Rebuild the deck

The deck is authored using `@oai/artifact-tool` plus the installed Presentations
skill validation helpers. Set the following paths to the installed runtime:

```bash
export NODE_PATH=/path/to/runtime/node_modules
export PRESENTATIONS_SKILL=/path/to/presentations/skill
export RUNTIME_PYTHON=/path/to/runtime/python3
export DECK_OUTPUT="$PWD/artifacts/HPML_Final_Presentation_Team28_rebuilt.pptx"
mkdir -p artifacts
node tools/build_presentation.mjs
```

The output must be a new file; validation does not overwrite an existing deck.
The builder also regenerates the Markdown speaker notes. A narrow packaging
helper fills a missing default font in newly generated chart workbooks and adds
source notes without changing their values, formulas or chart ranges.

## Hand off for review

Review the final results, slides and implementation diff against the base main
commit. The owner can merge the team branches and take the integration commit,
or inspect the complete local branch. No remote merge or push is part of this
local handoff. If a Git bundle is provided, clone its `ethan/final-integration`
branch into a new directory to review it without modifying an existing checkout.
