# Offline results walkthrough

Open `docs/results_demo.html` in a browser. It embeds audited saved measurements
and works without network access, credentials or a GPU. It is a results walkthrough,
not a live planner or simulator replay.

Suggested 60–90 second sequence:

1. Start on Hybrid. Explain the optimized full baseline and the 600 sampled tasks.
2. Compare mean planning time, then point to the success bars. Explain both the
   4.80× speedup and 4.5 percentage-point decrease in success.
3. Select Full (150 candidates). Show the simpler 1.95× speedup baseline and its
   higher success than Hybrid. This avoids implying the learned method dominates.
4. Select Reference G, then No reference G. Explain the 6.5-point observed success
   difference, while noting these are comparable architectures, not identical
   parameter counts.
5. Open the definitions section for timing scope and limitations.

For a live simulator demo, the trained weights and a CUDA environment are still
needed. Follow `reproduction.md` for a two-task functional run before rehearsal.
The historical PNGs in `results/*/rollouts.png` are available as static examples,
but they are from earlier open-loop runs and should not be labeled as the final
600-task rollout replay. No new simulation recording was created here.
