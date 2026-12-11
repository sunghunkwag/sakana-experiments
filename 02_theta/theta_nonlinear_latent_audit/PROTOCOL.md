# JEPA 2.1 + CfC + Theta-200M: preregistered CPU pilot
Predict the next 3-dimensional observable signal in irregularly sampled synthetic
streams. The rest of the tokens are noisy views of that state. No regime labels
are given to the models. This is not full V-JEPA pretraining or a test of AGI.
Official V-JEPA 2.1 masked predictor takes two frames of latent tokens and predicts
the masked third. Synthetic latent targets are fixed. A native ncps CfCCell consumes
the forecast and latest observation. A 3x256 live readout receives online updates.
Compare with same CfC cell reset every step, identical parameter count.
Source dynamics alone train the backbone and calibrate the output projection of the
actual 200M Theta decoder (low-rank delta based on source adaptation gradients).
Only the readout is updated in audit; backbone and tuned Theta remain frozen.
The actual decoder generates candidate weight directions in advance; online updates
use their span. All writer comparisons share identical starting weights, stream,
1 gradient/target, fixed update gain, anchor penalty and a replay/no-replay pair.
Equal rank checks: raw Theta, tuned Theta, source PCA, seeded random; include dense
update and frozen. No extra online validation or task IDs. Theta requires extra
offline compute. Replayed version uses one extra old target in the same audit
interval. Independent seeds 5201–5212. Shift regime held out, and old dynamics
return afterward. Per-stream normalized future error (lower better). Report early
first half of novel block (learning), late and first half of old return (retention).
Gate on 12 paired fresh seeds: tuned-replay >=5% lower mean new/early error than
the strongest replayed non-Theta arm and unmodified Theta, win >=9/12 against each,
with no >2% relative degradation on old return versus best replayed non-Theta.
Report all results even if gate fails. No claim of meta-RL or RSI (no reward-policy
updates and no recursive update-rule optimization). No audit-derived tuning.
