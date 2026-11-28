# Resume evidence — Experiment 08

Only results that a committed script generated and saved are listed. Every
claim names its baseline, conditions, uncertainty, source artifact and
reproduction command. Hypotheses that failed are listed separately so they
are not rephrased into claims.

**Common conditions.** Simulated one-link MuJoCo arm, Apple M4 CPU. Test
sets are scenario-disjoint from training; each scenario is one draw of mass,
damping, friction and policy. "10-step error" is open-loop position RMSE
over 2,603 rollout windows from 75 held-out scenarios. Learned numbers
average 5 training seeds unless stated. **CI** = 95% paired bootstrap over
held-out scenarios. Results are single-host and not independently
reproduced.

**Reproduce everything** (repository root, `uv sync --locked`):

```bash
X=experiments/08-physics-informed-dynamics
uv run python $X/scripts/build_dataset.py --config $X/configs/dataset-v1.toml --output /tmp/exp08-data   # byte-identical check
$X/scripts/run_pipeline.sh        # search → freeze → 104 runs → evaluate → benchmark → control → report
uv run python $X/scripts/supplementary.py --final
```

Artifacts: `results/report-v1/{tables.md,results.json,supplementary.json}`,
`results/benchmark-v1.json`, `results/control-v1/episodes.jsonl`,
`results/selection.json`, `results/study-v1/runs/*/checkpoint/history.json`.

---

## E1. History-conditioned physics-informed model cuts held-out forecast error

- **Problem.** A memoryless model cannot know an episode's hidden mass,
  damping, friction or disturbance, so it predicts an average robot.
- **Contribution.** A GRU encodes the last 4 observed states, torques and
  RK4 innovations into a context vector, held fixed during a rollout, that
  conditions an MLP residual on a nominal RK4 prior. It is trained with a
  10-step autoregressive loss.
- **Baselines.** Analytical RK4 with nominal parameters; the best memoryless
  learned model (delta MLP, same search budget, 5 seeds).
- **Result.** 10-step error 0.0048 ± 0.0003 rad, against 0.0331 for RK4 and
  0.0094 for delta.
  - **85.4% [82.4, 87.5] lower than RK4** (`tables.md`, Exp B)
  - **48.8% [41.9, 54.2] lower than delta MLP** (`supplementary.json`, `test_id.history_vs_delta`)
- **Limits.** The advantage shrinks with horizon and reverses at about
  60–70 steps. At 100 steps error is 0.404 vs 0.335 rad, with 16.1% vs 12.6%
  divergence. It costs 27% more inference compute than the fused physics
  model.
- **Interview follow-ups.** Why hold the context fixed instead of updating
  it each step? How do you know the history window doesn't leak future
  information? (`test_history_context_ignores_the_future`, aligned-history
  MPC test.) Why does the gain disappear at 100 steps?

## E2. Out-of-distribution generalization

- **Problem.** Will the model work on robots and conditions it never saw?
- **Contribution.** Six held-out shift sets, each defined before training:
  interpolated mass, extrapolated mass/damping/friction, near-limit starts,
  unseen policies, more noise, stronger disturbances.
- **Baseline.** Delta MLP, paired by window.
- **Result (history vs delta, 10-step error):**
  - extrapolated plant parameters: **42.1% [34.6, 48.3] lower**
  - near-limit high-speed starts: 51.6% [42.2, 58.1]
  - unseen torque policies: 42.3% [32.4, 50.0]
  - 0.5–1 N·m disturbances: 35.7% [31.2, 40.0]
  - interpolated mass: 18.9% [8.7, 29.0]
  - higher sensor noise: −2.0% [−13.9, 6.7], **no improvement**
- **Limits.** Only 50 scenarios per shift. Every learned model degrades by
  1.4–1.6× on parameter extrapolation relative to its own in-distribution error.
- **Interview follow-ups.** Why does noise break the history model? (Its
  identification signal is the innovation, which noise dominates.) How
  were interpolation and extrapolation separated without leakage? (A mass
  band excluded from ID sampling, with a test asserting it.)

## E3. Same accuracy with 90% less data (history model)

- **Result.** History trained on 10% of training scenarios (about 12k
  transitions per seed, 3 seeds) reaches 0.0056 rad 10-step error, **40.4%
  [32.1, 46.9] lower than delta trained on 100%** (0.0094)
  (`supplementary.json`, `history_10pct_vs_delta_full`).
- **Conditions.** Nested whole-scenario subsets; every subset gets the same
  number of optimizer updates as full data.
- **Limits.** This compares architectures across data budgets. It is not
  the planned physics-vs-delta claim (H2), which failed (see N2). At 5% data
  the history model becomes unstable (0.0143 ± 0.0118).
- **Interview follow-up.** Why equalize updates instead of epochs? (Smaller
  subsets would otherwise receive fewer gradient steps.)

## E4. 91% lower p95 inference latency at unchanged accuracy

- **Problem.** The learned MPC model was dominated by the RK4 prior: five
  substeps launch about 40 tiny tensor ops per call.
- **Contribution.** RK4 applied to a linear ODE with held input is exactly
  an affine map, so the prior was precomputed as one 2×2 matrix and one
  vector (equality tested to 1e-12 in float64), then traced with TorchScript.
- **Baseline.** The same trained physics-residual model, eager PyTorch,
  1 CPU thread.
- **Result** (`benchmark-v1.json`; 50 warm-up + 300 timed calls):
  - batch-1 p95: **288.8 → 25.8 µs (−91%)**; median 286.1 → 25.3 µs (11.3×)
  - 32-candidate × 30-step MPC preview: **9,790 → 2,041 µs (−79%)**
  - 10-step test error unchanged: 0.0095 → 0.0095 rad
- **Also measured and rejected:**
  - int8 dynamic quantization: 1.4–4× slower than eager, and 12× higher
    error for the direct model
  - Apple MPS: 3–12× slower at batch 1
- **Limits.** One machine, one load condition. The MPC planner's Python loop
  still puts p99 decision time at 10–14 ms.

## E5. Learned models in closed-loop MPC

- **Conditions.** Stage 5's locked cost and gains; 32 candidates × 30 steps;
  5 plant conditions × 30 cases; learned arms pooled over 3 seeds.
- **Result** (success rate vs MPC with RK4, paired by case;
  `tables.md`, closed-loop):
  - **MPC-history: +3.6 pp [+0.9, +6.7]**
  - MPC-physics: +2.2 pp [+0.4, +4.7]
  - Integral-PD: +14.0 pp [+4.7, +22.7]
- **How to state it.** An 85% reduction in prediction error produced only a
  few points of task success. Controller structure (integral action against
  friction) mattered more. No MPC arm succeeded under friction.
- **Interview follow-up.** "Why didn't better prediction translate into
  control?" Success needs steady-state torque against stiction; a
  receding-horizon cost without an integral term does not supply it.

## E6. Experimental rigor (methodology claims)

- Domain-randomized dataset: 120,833 training transitions, 47× the previous
  dataset's 2,540 total. Regenerated **byte-for-byte**: all 9 SHA-256s
  matched across two builds.
- Scenario-disjoint splits with automated checks for leakage, temporal
  continuity and held-out mass bands. Normalization fitted on training data
  only.
- Validation-only selection: 64 search trials, then a frozen
  `selection.json` before any test read. 104/104 declared runs trained;
  every failure case is kept in the aggregates.
- **Found and fixed an early-stopping flaw:** 25 of 50 runs were truncated
  during transient rollout blow-ups, spreading one configuration's seeds
  from 0.36 to 0.72 validation loss. The amendment and its evidence are
  recorded and the superseded runs archived.
- **Found and fixed a scoring flaw:** diverged predictions were being
  dropped from RMSE. They are now scored at the physical envelope.

## Negative results (do not rephrase as wins)

- **N1, H1 failed.** At matched 10-step loss the RK4 residual is only 1.7%
  [−0.0, 3.2] better than delta. At its selected one-step loss it is worse
  on average, because 2 of 5 seeds diverged in rollout.
- **N2, H2 failed.** The physics residual needed 100% of the data to match
  full-data delta: no data reduction.
- **N3, multi-step loss:** no effect on memoryless models in distribution
  (+0.1% [−2.0, 2.2]).
- **N4, regularization:** dropout 0.1 raised error 12%; weight decay had no
  measurable effect.

Validation-only (not a test claim): one-step training made the history
model's 10-step validation loss 26× worse (2.57 vs 0.100, seed 0).

---

## Three STAR resume bullets

- **Physics-informed dynamics model.** Built a history-conditioned
  physics-informed dynamics model (PyTorch GRU context encoder + RK4
  residual) for a domain-randomized MuJoCo arm. It reduced held-out 10-step
  forecast error 85% vs analytical RK4 and 49% (95% CI 42–54%) vs the best
  MLP baseline across 5 seeds, with 36–52% gains on 4 out-of-distribution
  shifts.
- **Leak-free experimentation pipeline.** Designed scenario-disjoint
  splits, 6 OOD test sets, successive-halving HPO, a 104-run multi-seed
  study and scenario-level bootstrap CIs. Found an early-stopping flaw that
  spread identical configs 2× apart, and showed the model trained on 10% of
  the data beats a full-data MLP by 40%.
- **Inference optimization and control.** Cut p95 inference latency 91%
  (289 → 26 µs) at unchanged accuracy by rewriting the RK4 prior as an exact
  affine map plus TorchScript. Integrated the models into MPC and showed
  that +3.6 pp task success from prediction was outweighed by +14 pp from
  integral feedback.
