## Experiment A — one-step accuracy on held-out in-distribution scenarios (`test_id`)

75 scenarios, 150 episodes, 27513 one-step windows (correlated within episodes).

| Predictor | Pos RMSE (rad) | Vel RMSE (rad/s) | Pos MAE | Vel MAE | Pos max | Vel max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No change | 1.59e-02 | 0.1365 | 1.07e-02 | 0.0537 | 0.088 | 4.697 |
| Constant velocity | 1.35e-03 | 0.1365 | 9.08e-04 | 0.0537 | 0.026 | 4.697 |
| RK4 (nominal) | 1.32e-03 | 0.1270 | 8.75e-04 | 0.0309 | 0.027 | 4.772 |
| MuJoCo (nominal) | 1.16e-03 | 0.0261 | 8.22e-04 | 0.0189 | 0.007 | 0.549 |
| MuJoCo oracle (true params) | 1.15e-03 | 0.0145 | 8.14e-04 | 0.0091 | 0.007 | 0.516 |
| Direct MLP (5 seeds) | 1.46e-03 | 0.0387 ± 0.0014 | 8.91e-04 | 0.0220 ± 0.0005 | 0.079 | 1.219 |
| Delta MLP (5 seeds) | 1.21e-03 | 0.0324 ± 0.0019 | 8.62e-04 | 0.0194 ± 0.0003 | 0.013 | 0.938 |
| Physics residual (5 seeds) | 1.19e-03 | 0.0459 ± 0.0201 | 8.43e-04 | 0.0223 ± 0.0044 | 0.012 | 1.538 |
| History residual (GRU) (5 seeds) | 1.18e-03 | 0.0264 ± 0.0009 | 8.33e-04 | 0.0139 ± 0.0004 | 0.013 | 0.873 |

Relative one-step **velocity** RMSE reduction (seed-averaged squared error, paired scenario-cluster bootstrap 95% CI):

| Model | vs RK4 nominal | vs MuJoCo nominal |
| --- | ---: | ---: |
| Direct MLP | 69.5% [64.0, 72.7] | -48.4% [-71.1, -31.6] |
| Delta MLP | 74.4% [69.1, 77.7] | -24.5% [-39.2, -12.0] |
| Physics residual | 61.2% [55.1, 64.9] | -89.1% [-118.1, -64.3] |
| History residual (GRU) | 79.2% [75.5, 81.4] | -1.3% [-16.8, 11.6] |

One-step velocity RMSE by state-action region (rad/s; learned = mean over 5 seeds):

| Region | n | RK4 | MuJoCo nominal | Direct MLP | Delta MLP | Physics residual | History residual (GRU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 27513 | 0.1270 | 0.0261 | 0.0387 | 0.0324 | 0.0459 | 0.0264 |
| interior | 21359 | 0.0258 | 0.0258 | 0.0252 | 0.0248 | 0.0253 | 0.0163 |
| near_limit | 6154 | 0.2642 | 0.0272 | 0.0670 | 0.0506 | 0.0825 | 0.0468 |
| high_speed | 2081 | 0.3510 | 0.0368 | 0.0762 | 0.0603 | 0.0973 | 0.0481 |
| low_speed | 6607 | 0.0511 | 0.0220 | 0.0237 | 0.0213 | 0.0274 | 0.0180 |
| frictional | 20344 | 0.1334 | 0.0268 | 0.0397 | 0.0334 | 0.0472 | 0.0270 |
| frictionless | 7169 | 0.1067 | 0.0240 | 0.0356 | 0.0296 | 0.0423 | 0.0248 |
| disturbed_episode | 7305 | 0.0832 | 0.0245 | 0.0290 | 0.0251 | 0.0345 | 0.0214 |

## Experiment B — open-loop rollouts on `test_id`

2603 windows of 100 steps (stride 5; overlapping).

| Predictor | h=1 | h=10 | h=25 | h=50 | h=100 | Divergence@100 | Invalid@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No change | 0.0156 | 0.1546 | 0.3700 | 0.6495 | 0.9919 | 0.597 | 0.000 |
| Constant velocity | 0.0012 | 0.0401 | 0.1916 | 0.5558 | 1.3201 | 0.623 | 0.365 |
| RK4 (nominal) | 0.0012 | 0.0331 | 0.1534 | 0.4380 | 0.9821 | 0.488 | 0.415 |
| MuJoCo (nominal) | 0.0011 | 0.0103 | 0.0544 | 0.1665 | 0.3925 | 0.180 | 0.000 |
| MuJoCo oracle (true params) | 0.0011 | 0.0017 | 0.0053 | 0.0140 | 0.0357 | 0.000 | 0.000 |
| Direct MLP | 0.0012 ± 0.0000 | 0.0100 ± 0.0002 | 0.0495 ± 0.0007 | 0.1473 ± 0.0024 | 0.3494 ± 0.0077 | 0.132 ± 0.005 | 0.000 ± 0.000 |
| Delta MLP | 0.0011 ± 0.0000 | 0.0094 ± 0.0000 | 0.0478 ± 0.0004 | 0.1426 ± 0.0015 | 0.3354 ± 0.0024 | 0.126 ± 0.004 | 0.000 ± 0.000 |
| Physics residual | 0.0011 ± 0.0000 | 0.0103 ± 0.0015 | 0.0498 ± 0.0023 | 0.1474 ± 0.0043 | 0.3458 ± 0.0087 | 0.127 ± 0.011 | 0.001 ± 0.002 |
| History residual (GRU) | 0.0011 ± 0.0000 | 0.0048 ± 0.0003 | 0.0286 ± 0.0021 | 0.1222 ± 0.0134 | 0.4043 ± 0.0563 | 0.161 ± 0.039 | 0.008 ± 0.006 |

Position RMSE reduction vs RK4 nominal at each horizon (paired cluster bootstrap):

| Model | h=10 | h=25 | h=50 | h=100 |
| --- | ---: | ---: | ---: | ---: |
| Direct MLP | 69.8% [62.7, 74.8] | 67.7% [59.6, 74.0] | 66.4% [58.6, 73.0] | 64.4% [56.8, 71.0] |
| Delta MLP | 71.5% [64.3, 76.9] | 68.8% [60.7, 75.3] | 67.4% [59.6, 74.0] | 65.8% [58.0, 72.4] |
| Physics residual | 68.6% [62.0, 73.3] | 67.5% [59.5, 73.7] | 66.3% [58.5, 73.0] | 64.8% [56.9, 71.4] |
| History residual (GRU) | 85.4% [82.4, 87.5] | 81.3% [77.0, 84.4] | 72.0% [65.3, 77.7] | 58.5% [49.9, 65.8] |

## Experiment C — out-of-distribution generalization (10-step position RMSE, rad)

Gap = OOD / test_id error ratio (>1 means degradation). Interpolation: held-out mass band inside the training range. Extrapolation: everything else.

| Split | kind | RK4 | MuJoCo nominal | Direct MLP | Delta MLP | Physics residual | History residual (GRU) | Physics vs RK4 | History vs Physics |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test_id | in_distribution | 0.0331 | 0.0103 | 0.0100 ± 0.0002 | 0.0094 ± 0.0000 | 0.0103 ± 0.0015 | 0.0048 ± 0.0003 | 68.6% [62.0, 73.3] | 53.6% [48.8, 57.5] |
| ood_mass_interp | interpolation | 0.0255 | 0.0047 | 0.0048 ± 0.0002 | 0.0036 ± 0.0002 | 0.0045 ± 0.0020 | 0.0029 ± 0.0001 | 80.9% [77.1, 83.2] | 39.6% [29.3, 47.7] |
| ood_params_extrap | extrapolation | 0.0252 | 0.0200 | 0.0151 ± 0.0003 | 0.0133 ± 0.0007 | 0.0149 ± 0.0005 | 0.0076 ± 0.0013 | 41.0% [34.3, 47.9] | 48.1% [41.8, 53.5] |
| ood_initial_state | extrapolation | 0.0489 | 0.0107 | 0.0124 ± 0.0002 | 0.0107 ± 0.0001 | 0.0170 ± 0.0124 | 0.0052 ± 0.0003 | 58.6% [37.4, 79.0] | 74.4% [51.8, 84.0] |
| ood_actions | extrapolation | 0.0424 | 0.0129 | 0.0127 ± 0.0003 | 0.0119 ± 0.0001 | 0.0128 ± 0.0010 | 0.0069 ± 0.0005 | 69.8% [61.8, 77.2] | 46.2% [37.9, 52.9] |
| ood_noise | extrapolation | 0.0385 | 0.0129 | 0.0132 ± 0.0002 | 0.0130 ± 0.0001 | 0.0136 ± 0.0011 | 0.0133 ± 0.0004 | 64.5% [50.5, 72.3] | 2.5% [-7.4, 9.9] |
| ood_disturbance | extrapolation | 0.0337 | 0.0121 | 0.0116 ± 0.0002 | 0.0108 ± 0.0001 | 0.0115 ± 0.0010 | 0.0069 ± 0.0001 | 65.8% [56.0, 72.6] | 39.7% [35.7, 43.5] |

Generalization gap (OOD / test_id ratio of 10-step position RMSE, seed means):

| Split | RK4 | Direct MLP | Delta MLP | Physics residual | History residual (GRU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ood_mass_interp | 0.77 | 0.48 | 0.38 | 0.44 | 0.61 |
| ood_params_extrap | 0.76 | 1.51 | 1.41 | 1.44 | 1.58 |
| ood_initial_state | 1.48 | 1.24 | 1.14 | 1.65 | 1.08 |
| ood_actions | 1.28 | 1.27 | 1.26 | 1.24 | 1.42 |
| ood_noise | 1.16 | 1.32 | 1.38 | 1.32 | 2.76 |
| ood_disturbance | 1.02 | 1.16 | 1.15 | 1.11 | 1.44 |

## Experiment D — sample efficiency (test_id, 10-step position RMSE, mean ± std over 3 seeds)

Nested whole-scenario subsets with the same number of optimizer updates as full data.

| Fraction | Direct MLP | Delta MLP | Physics residual | History residual (GRU) |
| ---: | ---: | ---: | ---: | ---: |
| 5% | 0.0408 ± 0.0297 | 0.0174 ± 0.0049 | 0.0164 ± 0.0019 | 0.0143 ± 0.0118 |
| 10% | 0.0164 ± 0.0063 | 0.0214 ± 0.0101 | 0.0111 ± 0.0009 | 0.0056 ± 0.0001 |
| 25% | 0.0106 ± 0.0010 | 0.0102 ± 0.0004 | 0.0195 ± 0.0122 | 0.0050 ± 0.0000 |
| 50% | 0.0099 ± 0.0001 | 0.0095 ± 0.0005 | 0.0103 ± 0.0015 | 0.0050 ± 0.0001 |
| 100% | 0.0099 ± 0.0001 | 0.0094 ± 0.0000 | 0.0093 ± 0.0000 | 0.0048 ± 0.0004 |

Smallest physics-residual training fraction whose mean error is at or below the full-data baseline mean:

- physics_matches_full_direct: fraction=1.0, data reduction=0%
- physics_matches_full_delta: fraction=1.0, data reduction=0%

## Experiment E — ablations (seeds 0–2, paired with `main` seeds 0–2)

| Change | Control | test_id 10-step pos RMSE | control | Δ% | ood_params_extrap 10-step | control | Δ% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| delta (no physics prior) | physics | 0.0094 ± 0.0000 | 0.0093 ± 0.0000 | +1.6% | 0.0132 ± 0.0007 | 0.0146 ± 0.0002 | -9.2% |
| no normalization | physics | 0.0096 ± 0.0001 | 0.0093 ± 0.0000 | +3.1% | 0.0143 ± 0.0002 | 0.0146 ± 0.0002 | -1.7% |
| train-horizon-10 | physics | 0.0093 ± 0.0000 | 0.0093 ± 0.0000 | -0.1% | 0.0138 ± 0.0001 | 0.0146 ± 0.0002 | -5.0% |
| history encoder added | physics | 0.0048 ± 0.0004 | 0.0093 ± 0.0000 | -48.0% | 0.0081 ± 0.0016 | 0.0146 ± 0.0002 | -44.6% |
| history w/o physics prior | history | 0.0049 ± 0.0001 | 0.0048 ± 0.0004 | +2.6% | 0.0081 ± 0.0008 | 0.0081 ± 0.0016 | +0.5% |
| no weight decay | physics | 0.0093 ± 0.0000 | 0.0093 ± 0.0000 | +0.0% | 0.0146 ± 0.0002 | 0.0146 ± 0.0002 | +0.0% |
| dropout 0.1 | physics | 0.0104 ± 0.0002 | 0.0093 ± 0.0000 | +12.1% | 0.0153 ± 0.0003 | 0.0146 ± 0.0002 | +5.0% |
| single policy family (pd_tracking) | physics-mixed-matched | 0.0209 ± 0.0058 | 0.0095 ± 0.0002 | +119.9% | 0.0172 ± 0.0025 | 0.0155 ± 0.0013 | +11.0% |

Δ% > 0 means the change made error worse than its control. Single-policy and mixed control use the same scenario count and update budget.

## Inference benchmark

Hardware: Apple M4, macOS-26.4-arm64-arm-64bit, torch 2.15.0. 50 warm-up + 300 timed calls per cell.

| Variant | Device | Threads | Params | Size (KB) | b=1 median / p95 (µs) | b=4096 rows/s | MPC 32×30 median (µs) | 10-step RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rk4_prior | cpu | 1 | 0 | 1.3 | 231.1 / 243.8 | 1.08e+07 | 7075 | 0.0370 |
| rk4_prior/fused | cpu | 1 | 0 | 1.3 | 7.2 / 7.5 | 6.6e+07 | 248 | 0.0370 |
| direct/eager | cpu | 1 | 133122 | 524.8 | 40.4 / 41.6 | 6.34e+05 | 3711 | 0.0102 |
| direct/eager | cpu | 8 | 133122 | 524.8 | 40.5 / 42.0 | 1.28e+06 | 3710 | 0.0102 |
| direct/eager | mps | 1 | 133122 | 524.8 | 468.3 / 491.9 | 3.68e+06 | 7915 | n/a |
| direct/torchscript | cpu | 1 | 133122 | 525.0 | 26.1 / 26.7 | 6.29e+05 | 3453 | 0.0102 |
| direct/int8-dynamic | cpu | 1 | packed int8 | 139.7 | 163.7 / 174.7 | 1.49e+05 | 10407 | 0.1187 |
| delta/eager | cpu | 1 | 33794 | 136.8 | 37.7 / 39.0 | 1.32e+06 | 2355 | 0.0097 |
| delta/eager | cpu | 8 | 33794 | 136.8 | 38.3 / 39.4 | 2.55e+06 | 2359 | 0.0097 |
| delta/eager | mps | 1 | 33794 | 136.8 | 280.4 / 340.5 | 5.89e+06 | 7771 | n/a |
| delta/torchscript | cpu | 1 | 33794 | 137.0 | 23.0 / 23.5 | 1.34e+06 | 1911 | 0.0097 |
| delta/int8-dynamic | cpu | 1 | packed int8 | 41.5 | 140.4 / 141.5 | 4.75e+05 | 6168 | 0.0101 |
| physics/eager | cpu | 1 | 33794 | 136.8 | 286.1 / 288.8 | 1.18e+06 | 9790 | 0.0095 |
| physics/eager | cpu | 8 | 33794 | 136.8 | 282.8 / 285.3 | 2.36e+06 | 9745 | 0.0095 |
| physics/eager | mps | 1 | 33794 | 136.8 | 913.9 / 932.9 | 2.82e+06 | 28889 | n/a |
| physics/torchscript | cpu | 1 | 33794 | 137.0 | 195.7 / 197.0 | 1.22e+06 | 7066 | 0.0095 |
| physics/fused-prior | cpu | 1 | 33794 | 136.8 | 45.7 / 46.6 | 1.29e+06 | 2622 | 0.0095 |
| physics/fused-prior+torchscript | cpu | 1 | 33794 | 137.0 | 25.3 / 25.8 | 9.07e+05 | 2041 | 0.0095 |
| physics/int8-dynamic | cpu | 1 | packed int8 | 41.5 | 392.0 / 402.6 | 4.54e+05 | 13372 | 0.0101 |
| history/eager | cpu | 1 | 51690 | 208.2 | 289.3 / 291.5 | 9.15e+05 | 10152 | 0.0046 |
| history/eager | cpu | 8 | 51690 | 208.2 | 284.8 / 286.6 | 1.86e+06 | 10086 | 0.0046 |
| history/fused-prior | cpu | 1 | 51690 | 208.2 | 56.4 / 62.4 | 9.34e+05 | 3339 | 0.0046 |
| history/eager | mps | 1 | 51690 | 208.2 | 959.4 / 1003.1 | 2.6e+06 | 33682 | n/a |
| physics/width8+fused | cpu | 1 | 194 | 5.6 | 39.8 / 47.1 | 7.93e+06 | 1390 | 0.0118 |
| physics/width16+fused | cpu | 1 | 642 | 7.3 | 40.0 / 48.6 | 6.12e+06 | 1629 | 0.0113 |
| physics/width32+fused | cpu | 1 | 2306 | 13.8 | 40.1 / 48.8 | 4.03e+06 | 1741 | 0.0100 |
| physics/width64+fused | cpu | 1 | 8706 | 38.8 | 45.1 / 46.6 | 2.36e+06 | 2073 | 0.0097 |
| physics/width128+fused | cpu | 1 | 33794 | 136.8 | 47.3 / 48.5 | 1.3e+06 | 2700 | 0.0095 |
| physics/width256+fused | cpu | 1 | 133122 | 524.8 | 49.0 / 50.7 | 6.18e+05 | 4022 | 0.0094 |

## Closed-loop control (30 cases per condition; learned arms pooled over 3 model seeds)

| Condition | Controller | Success | Median tracking RMSE (rad) | Median settling (s) | Median effort | Limit violations | p99 decision (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nominal | pd | 100% | 0.3060 | 1.60 | 0.263 | 0 | 0.01 |
| nominal | integral_pd | 100% | 0.3038 | 1.64 | 0.266 | 0 | 0.02 |
| nominal | mpc_rk4 | 100% | 0.2734 | 1.41 | 0.845 | 0 | 9.00 |
| nominal | MPC-physics | 100% | 0.2758 | 1.41 | 0.865 | 0 | 11.31 |
| nominal | MPC-history | 100% | 0.2755 | 1.42 | 0.863 | 0 | 14.39 |
| heavy | pd | 100% | 0.3481 | 1.71 | 0.488 | 0 | 0.01 |
| heavy | integral_pd | 63% | 0.3475 | 1.67 | 0.496 | 0 | 0.01 |
| heavy | mpc_rk4 | 100% | 0.3204 | 1.51 | 1.431 | 0 | 9.06 |
| heavy | MPC-physics | 100% | 0.3202 | 1.50 | 1.363 | 0 | 10.15 |
| heavy | MPC-history | 100% | 0.3211 | 1.53 | 1.414 | 0 | 11.97 |
| friction | pd | 0% | 0.2839 | n/a | 0.196 | 0 | 0.01 |
| friction | integral_pd | 100% | 0.2794 | 1.77 | 0.198 | 0 | 0.01 |
| friction | mpc_rk4 | 0% | 0.2564 | n/a | 0.764 | 0 | 7.87 |
| friction | MPC-physics | 0% | 0.2566 | n/a | 0.745 | 0 | 10.12 |
| friction | MPC-history | 0% | 0.2548 | n/a | 0.765 | 0 | 12.10 |
| heavy_friction_extrap | pd | 77% | 0.3569 | 1.92 | 0.435 | 0 | 0.01 |
| heavy_friction_extrap | integral_pd | 87% | 0.3532 | 1.87 | 0.445 | 0 | 0.01 |
| heavy_friction_extrap | mpc_rk4 | 83% | 0.3238 | 1.54 | 1.532 | 0 | 9.79 |
| heavy_friction_extrap | MPC-physics | 93% | 0.3231 | 1.50 | 1.483 | 0 | 11.16 |
| heavy_friction_extrap | MPC-history | 91% | 0.3238 | 1.51 | 1.572 | 0 | 12.96 |
| disturbance | pd | 20% | 0.3429 | 2.58 | 0.420 | 0 | 0.01 |
| disturbance | integral_pd | 27% | 0.3429 | 2.37 | 0.423 | 0 | 0.01 |
| disturbance | mpc_rk4 | 23% | 0.3118 | 2.50 | 1.114 | 0 | 8.59 |
| disturbance | MPC-physics | 24% | 0.3157 | 2.52 | 1.167 | 0 | 11.14 |
| disturbance | MPC-history | 33% | 0.3139 | 2.51 | 1.256 | 0 | 12.75 |

Success-rate difference vs MPC-RK4 over all conditions (paired by case, 95% bootstrap CI, pp):

- pd: -2.0 pp [-4.7, +0.7]
- integral_pd: +14.0 pp [+4.7, +22.7]
- mpc_learned:main/physics: +2.2 pp [+0.4, +4.7]
- mpc_learned:main/history: +3.6 pp [+0.9, +6.7]
