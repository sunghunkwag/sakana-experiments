# Actual per-step Theta decoder: small early gain over tangent, not over dense
Fresh seeds 5311–5322, 12 paired streams, 72 updates per stream. MSE normalized
by the stream target energy, smaller is better. Same features, starting head,
observations, replay rule, update gain and total update count in all learning
arms. Online FLOPs are not matched.

| Writer | early after change | late after change | early after old rule returns |
|---|---:|---:|---:|
| Tuned Theta nonlinear | .618437 | .495475 | .249248 |
| Tuned Theta tangent | .633108 | .509234 | .250808 |
| Tuned Theta fixed secants (prior method) | .621286 | .465915 | .270797 |
| Original Theta nonlinear | .634375 | .501489 | .237567 |
| Original Theta tangent | .637984 | .505430 | .244236 |
| PCA | .556101 | .409476 | .268388 |
| Dense | .537979 | .366812 | .266027 |
| Frozen | .656298 | .529002 | .246252 |

Early change versus tuned tangent: 2.32% lower, 8/12 wins, paired bootstrap CI
for absolute reduction .00341 to .02658. Versus original fixed-secant method
with tuned weights: only .46% lower, 7/12 wins, CI includes zero; fixed secants
win later in the new regime. Versus default dense update: 14.96% higher error,
3/12 wins; tuned nonlinear did recover old behavior faster than dense, but it
did not beat the original nonlinear Theta or frozen on that return metric.
The predeclared 5% + 9/12 joint adoption gate failed.

Mechanism verified: 72 batched nonlinear decoder forwards and direct
autograd backward passes for each exact arm, 12 streams per batch. Theta base
and previously tuned output weights remain frozen online; the eight latent
coordinates change and the head is reconstructed each step relative to the
original head. On the tuned arm gradient agreement with the starting tangent
began at cosine .999, then was .908 at step 48. The small-step tangent is a
numerical approximation. Exact tuned update loop took 15.45 s on CPU with
three Torch threads versus .0166 s dense (both exclude backbone and setup).
This measures the test harness, not a hardware-independent throughput ratio.
No full-dimensional latent search, meta-RL, AGI, or RSI claim.
