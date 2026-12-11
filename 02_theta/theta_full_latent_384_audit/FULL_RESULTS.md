# All-coordinate Theta audit

12 fresh paired synthetic streams, 72 steps each. Masked V-JEPA 2.1 predictor and elapsed-time CfC feature model are unchanged. All arms start at the same 3×256 head. Lower normalized MSE is better.

| Writer | New first 12 | New last 12 | Old returns first 12 |
|---|---:|---:|---:|
| tuned_full | 0.446524 | 0.674022 | 0.271147 |
| raw_full | 0.438355 | 0.684583 | 0.241605 |
| tuned_eight | 0.444412 | 0.645284 | 0.251492 |
| dense | 0.400401 | 0.444762 | 0.297072 |
| frozen | 0.449977 | 0.707971 | 0.232406 |

## Paired new-rule comparisons
Positive relative reduction favors tuned full. Bootstrap interval is absolute error difference.

- vs dense: -11.52%, 3/12 wins, 95% bootstrap interval [-0.097275, -0.002090].
- vs tuned_eight: -0.48%, 6/12 wins, 95% bootstrap interval [-0.026015, +0.021475].
- vs raw_full: -1.86%, 5/12 wins, 95% bootstrap interval [-0.022854, +0.006482].

Gate pass: False. First returning window ratio vs dense: 0.9127.

## Was it truly full space?
The head is represented by 3 tokens × 128 values = 384 latent coordinates. All 384 are differentiated in each full arm; no rank mask or span is imposed. An isotropic per-step norm cap applies; Theta and backbone weights remain frozen online. The tuned raw output projection difference was trained in the earlier source-only task.

| Arm | Coordinates moved, median | Final displacement outside old 8D chart | Cap rate | Actual/target weight-step norm p5/p50/p95 | Loop seconds |
|---|---:|---:|---:|---:|---:|
| tuned_full | 384 | 94.78% | 0.00% | 0.786/0.978/1.123 | 16.94 |
| raw_full | 384 | 93.92% | 0.23% | 0.783/0.986/1.148 | 20.17 |
| tuned_eight | 384 | 0.00% | 76.04% | 0.252/0.645/1.013 | 21.70 |

Dense loop seconds: 0.0120; the same samples and update counts do not imply equal compute.
The 8D control can move many individual coordinates through an 8-dimensional span; count alone does not prove dimensional freedom. Support for full-dimensional movement is the unprojected gradient and displacement outside that span.
Cap usage and nonlinearity mean exact realized magnitude need not be matched, especially for the 8D control. Even exact weight-step norm would not guarantee the same induced change in predicted values. Do not interpret the rank comparison as purely causal if cap rates or effective steps differ.
No claim of unrestricted updating throughout the entire hybrid, meta-RL, recursive self-improvement, or AGI.
