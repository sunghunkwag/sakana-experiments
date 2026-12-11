# CPU audit: integration works, Theta upgrade not adopted
12 untouched synthetic streams (5201–5212), 72 predictions each, one fixed
backbone initialization; source regimes 0 and 1, new audit regime 2 or 3, then 0.
No regime identity is passed in. Normalized mean squared prediction error, lower
is better. Numbers are means over paired streams. Replay arms use the same old
targets. Replay versus non-replay is not equal compute.

| Arm | old | new first 12 | new last 12 | old returns first 12 |
|---|---:|---:|---:|---:|
| unchanged Theta 200M + replay | .21934 | .55505 | .55226 | .31361 |
| **modified Theta 200M + replay** | .22912 | .53837 | .48920 | .34371 |
| Equal-rank source PCA + replay | .23705 | .50258 | .43698 | .36028 |
| Equal-rank random + replay | .22420 | .56829 | .58335 | .30577 |
| Dense + replay | .24111 | .47105 | .37009 | .35803 |
| CfC memory reset + dense + replay | .24850 | .45815 | .34486 | .36319 |
| No online updates | .22579 | .57160 | .59435 | .30844 |
| Modified Theta without replay | .22469 | .52156 | .46578 | .37686 |
| Dense without replay | .24486 | .45530 | .37256 | .43333 |

The modified Theta improved mean early adaptation error by 3.01% vs unchanged
Theta at equal replay, with only 3/12 seed wins (paired bootstrap CI on the
absolute reduction: −.03368 to +.08954). Versus dense at equal replay the early
error was 14.29% higher (3/12 wins), and versus the early empirical winner the
error was 17.51% higher (4/12 wins). On old return its error was 12.41% over the
best replayed retention arm (random, itself barely adapting). The preregistered
joint gate did not pass. The CfC state-reset arm is separately trained with the
same size, source streams and seed; it is not a pointwise causal decomposition.
No claim that liquid networks in general cannot help.

## What was genuinely run
- Original Meta V-JEPA 2.1 masked predictor source, CPU-small random init, four
  native attention blocks and masked/context outputs. Our surrogate trains on
  artificial latent tokens, not video pixels; no Meta encoder or official
  V-JEPA checkpoint, no multiscale teacher or full original training recipe.
- Original ncps PyTorch CfCCell, actual irregular elapsed time and recurrent
  state input. No API calls, autonomous deployment or third-party edits.
- Actual pretrained Theta-200M encoder/decoder, exact tokenization and compatible
  classifier LAPE. A low-rank modification of its existing decoder output
  projection learned on source support/query tasks then was physically added to
  that parameter. Its Frobenius norm is 12.97% of the original layer weight norm;
  the rollout directions were decoded again and checked against the applied
  parameter change. The finite difference weights are used as an update subspace,
  not a new full 200M inference call at every stream step. The actual forecasting
  head has all 768 weights active and starts identically across writer controls.
  Free-running reconstructed anchors were not used, avoiding a starting-point
  confound. No matched offline-pretraining FLOP claim.
- Torch 2.15.0+cpu, 3 Torch threads, ~34 s first full run, excludes downloads and
  verification. Not an AGI experiment; meta-RL and recursive self-improvement
  were not tested. The next discriminating hypothesis is to write only when
  latent-prediction errors keep indicating a real regime change, compared with
  a simple fixed change detector at the same online cost.

Descriptive split (six streams per regime): on regime 2 tuned Theta improved
.76043 to .72308 but dense reached .58519; on regime 3 tuned Theta .35365 vs
unchanged Theta .34967 and dense .35691. The pooled mean difference did not
reflect a consistent Theta win across hidden regimes.
