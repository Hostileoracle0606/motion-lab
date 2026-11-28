# Experiment 08 — Audit, critical path and progress tracker

Status vocabulary follows `docs/engineering-standards.md`. Nothing below is
"Measured" until its artifact exists under `results/` and was produced by a
committed script.

## Phase 0 — Repository audit (2026-11-27, `main` @ `3188347`)

### Reusable infrastructure

| Asset | Location | Reuse in Experiment 08 |
| --- | --- | --- |
| Checksummed one-link MJCF (J≈0.2324 kg m², b=0.05, ±π/2 soft limit, ±3 N m, 2 ms physics, 10 ms control) | `01-feedback-control/models/one_link.xml` | Base plant; per-episode XML mutation of mass/damping/friction (same pattern as `model_predictive_control.plant.MujocoPlant`) |
| `DynamicsState`, `DynamicsContext`, `Predictor` protocol | `forward_dynamics.types` | All learned predictors implement `predict` + `predict_batch` at this seam |
| Analytical RK4 (unconstrained damped rotor), dry-friction analytical | `forward_dynamics.analytical`, `.dry_friction` | Nominal physics prior for residual models; baseline |
| No-change / constant-velocity baselines | `forward_dynamics.baselines` | Baselines (vectorized equivalents, cross-checked in tests) |
| Stateless MuJoCo predictor | `forward_dynamics.mujoco_predictor` | Nominal simulator reference |
| Random shooting / batched MPC, closed-loop runner, PD + integral controllers, mass/friction-shift truth plant | `model_predictive_control.*` | Phase 7 closed loop, unchanged |
| Train-only normalization, boundary-aware windows, checkpoint bundles | `learned_dynamics.*` | Design patterns; code is hard-bound to dataset-v1 and its context, so it is not imported |

### Limitations of the current data (Experiment 02 dataset-v1)

- 2,540 transitions, 8 episodes, 4 scenarios, 1 collection seed.
- Actions come only from P/PD controllers moving between two fixed targets, so
  state–action coverage is a thin manifold (strongly correlated q, v, u).
- One physical configuration (no mass/damping/friction variation), no
  observation noise, no disturbances.
- Test = one scenario (two episodes). Any confidence interval over it is
  dominated by within-episode correlation.

### Existing baselines and published learned result

- Stage 3: no-change, constant velocity, analytical RK4 at three step sizes,
  MuJoCo reference.
- Stage 4: 3→32→32→2 tanh residual MLP, 45 runs (5 init seeds × 6 variants +
  diagnostics), width/history/loss ablations, CPU/MPS timing.
- Stage 5 diagnostic (`results/integral-guided-planning-v1.md`): under
  payload+friction the published learned model's 30-step position error was
  0.202 rad vs 0.020 rad for RK4 on fast-motion windows. **The learned model
  is an order of magnitude worse than physics outside its training manifold.**
  This is the concrete gap Experiment 08 targets.

### Evaluation methodology weaknesses found

1. Overlapping rollout windows from two test episodes are summarized as if
   independent; seeds are training seeds, not data seeds.
2. No out-of-distribution plant, noise or action-family test set.
3. No episode-level (cluster) uncertainty estimates.
4. Learned models were never compared against physics *with a learned
   correction*; the comparison was learned-vs-physics.

### Leakage risks to control

- Adjacent/overlapping windows crossing partitions → partition by whole
  scenario (parameter draw × policy), windows built inside one episode.
- Normalization fitted on non-train data → fit on train windows only, saved
  with the checkpoint.
- Hyperparameters chosen on test → search sees train/validation only; test
  and OOD loaders are gated behind an explicit `--final` flag after selection
  is frozen to `results/selection.json`.
- Parameter-band leakage for interpolation OOD → train/val/test-ID draws reject
  the held-out mass band; a test asserts it.

### Missing capabilities (all added in this experiment)

Domain-randomized generator; action-policy families; observation noise and
unobserved disturbances; OOD splits; batched/vectorized physics baselines;
four model families; multi-step loss; HPO; nested-subset training; cluster
bootstrap; latency benchmark; MPC integration of the new models.

### Compute decision

The state is 2-D and models have ≤ ~20k parameters. On an Apple M4 (10 cores,
16 GB) CPU training at these sizes is faster than MPS because of launch overhead
(already measured in Stage 4). A remote GPU would add transfer and
orchestration cost without reducing wall time, so Hugging Face GPU jobs were
**not** used. This is revisited only if a run exceeds a 30-minute local budget.

### Design choice: a new experiment, not an edit of 04

Experiment 04's code and evidence are frozen to dataset-v1 by hash. Rewriting
it would invalidate published, reproduced evidence. Experiment 08 depends on
01/03/05 packages through their public interfaces and leaves 01–05 unchanged.
Numbering skips 06/07, which the roadmap reserves for latent and hierarchical
work.

## Hypotheses

- **H1 (physics residual).** On held-out scenarios, `RK4_nominal + g_θ` has
  lower one-step and rollout RMSE than RK4-nominal, direct MLP and delta MLP,
  because RK4 already captures inertia/damping and g_θ only has to model
  limits, friction and parameter offsets.
- **H2 (sample efficiency).** The physics residual reaches the full-data
  delta-MLP accuracy with a fraction of the data.
- **H3 (history).** With per-episode hidden mass/damping/friction, a GRU over
  recent (observation, action) history beats the memoryless residual model,
  most strongly under parameter extrapolation.
- **H4 (multi-step loss).** Training through a 10-step rollout reduces long-
  horizon error relative to one-step training, at equal update budget.
- **H5 (control).** Lower prediction error under shifted plants yields better
  MPC tracking than nominal-RK4 MPC. This is tested, not assumed.

## Dependency-ordered plan and tracker

| # | Milestone | Depends on | Status |
| --- | --- | --- | --- |
| M1 | Randomized generator, policies, splits, manifest, validation, coverage diagnostics | — | done (byte-identical rebuild) |
| M2 | Vectorized baselines (no-change, const-vel, RK4-nominal, MuJoCo nominal/oracle) | M1 | done |
| M3 | Four model families + windows + train loop + checkpoints | M1 | done |
| M4 | **First valid learned benchmark** (one seed, default HPs, validation only) | M2, M3 | done |
| M5 | HPO on validation; freeze `selection.json` | M4 | done (amended 2026-11-28: early stopping removed, validation evidence) |
| M6 | Final study: 5 seeds, Exp A–C on test/OOD with cluster bootstrap | M5 | done (104/104 runs) |
| M7 | Exp D sample efficiency, Exp E ablations | M5 | done |
| M8 | Inference benchmark + Pareto | M6 | done |
| M9 | Closed-loop MPC vs PD/RK4-MPC | M6 | done (1,350 episodes) |
| M10 | Report, figures, RESUME_EVIDENCE.md | all | done |
| M11 | Independent clean-checkout reproduction | M10 | open |
