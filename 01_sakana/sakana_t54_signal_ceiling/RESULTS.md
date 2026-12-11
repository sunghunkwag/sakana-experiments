# T54 results: the m13 gate had no ceiling to clear, and eight unbiased support worlds were not quite enough signal

Pre-registered at 2026-12-11 11:58 KST (commit 595a0f7); results computed by
the next scheduled run at 19:54 KST with the frozen files unchanged
(`sha256sum -c FROZEN.sha256`: OK; Python 3.13.18, numpy 2.5.3, 2 CPU cores,
whole `reproduce.sh` 24 s). Raw files: `raw/oracle.json`, `raw/dev.json`,
`raw/1231.json`–`raw/1254.json`, `raw/summary.json`.

## Gate verdicts

| Gate | Predicted | Result | Numbers |
|---|---|---|---|
| G1 ceiling | pass | **pass** | c(m13) = 0.000 (the late-best m13 recipe is the dev-fixed recipe Cg itself, .51851); c(m16) = .21385 (anchor-source Ad .40763 vs Cg .51851; s.e. of the late difference .0020) |
| G2 positive control (orc×m13) | pass | **pass** | carry .5255 vs wipe .6860 late: +23.4% relative, 21/24 seed wins, 95% CI of (wipe − carry) [+.1038, +.2187] |
| G3 ladder (primary empirical gate) | pass | **fail** | p8u×m13 signal test fails: +19.2%, **18/24** wins (20 required), CI [+.0822, +.2064]. p1×m13 fails as predicted: −1.7%, 10/24, CI [−.1217, +.0921] |
| G4 credit (orc×m13 carry vs formula-only) | fail | fail | +8.6%, 12/24, CI [+.0037, +.1056] |
| Promotion (meta gate, primary p8u×m16) | fail | **fail** | carry .5050 vs dev-fixed .4944 (−2.1%), formula-only .5007 (−0.9%); joint wins 6/24. No deployable cell passed. |

Pre-registered classification: **signal-bound beyond eight unbiased support
worlds**. The primary empirical gate (G3) failed, so T54 does not license
continuing the carry line.

## All eight cells, late phase (generations 18–23, 1,008 blind worlds per cell)

Mean squared error, lower is better. Fixed controls are the same in every
cell: dev-fixed Cg .4944, anchor .3958.

| Cell | carry | wipe | formula | random | carry vs wipe | wins vs wipe | CI (wipe − carry) | joint | growth |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| p1×m13 | 1.0615 | 1.0439 | 1.0840 | 1.1796 | −1.7% | 10/24 | [−.1217, +.0921] | 0 | +11.4 pp |
| p8×m13 | .8189 | .8668 | .8091 | .8914 | +5.5% | 14/24 | [+.0027, +.0928] | 0 | −9.7 pp |
| p8u×m13 | .6066 | .7505 | .6198 | .7005 | +19.2% | 18/24 | [+.0822, +.2064] | 4 | +4.0 pp |
| orc×m13 | .5255 | .6860 | .5751 | .6638 | +23.4% | 21/24 | [+.1038, +.2187] | 3 | +3.2 pp |
| p1×m16 | .9144 | .9094 | .9629 | .9533 | −0.6% | 11/24 | [−.1405, +.1355] | 1 | +20.5 pp |
| p8×m16 | .8184 | .8068 | .7525 | .7355 | −1.4% | 15/24 | [−.1255, +.0952] | 2 | +0.2 pp |
| p8u×m16 | .5050 | .6519 | .5007 | .6079 | +22.5% | 21/24 | [+.0818, +.2111] | 6 | +24.2 pp |
| orc×m16 | .4403 | .6120 | .4481 | .5340 | +28.1% | 22/24 | [+.1242, +.2240] | 8 | +3.6 pp |

## What this says about T50–T53

- **The m13 dev-fixed comparison was unwinnable.** In T53's menu the best
  late recipe in expectation is the dev-fixed recipe itself (c(m13) = 0 on
  262,144 oracle worlds). Because blind worlds are drawn independently of
  selection, no selector that applies one m13 recipe per generation can beat
  it in expectation. T53's failure against dev-fixed therefore says nothing
  about carry. The ceiling exists once the anchor source is in the menu
  (21.4%).
- **The selection signal binds carry-versus-wipe.** With the one-world proxy
  T53 used, carry does not beat wipe (−1.7%). With eight support worlds and
  the late bias removed, carry beats wipe by 19.2% with a positive interval,
  but in 18/24 seeds rather than the 20/24 the gate required. With eight
  worlds and the bias kept (p8), the gain falls to 5.5% in 14/24: late proxy
  bias costs most of the signal.
- **The mechanism binds the comparison with fixed recipes.** Even with the
  non-deployable oracle signal, carry's one-token local search, three
  candidate scores per generation, stays above the menu's best fixed recipe
  late (orc×m13 −6.3% vs Cg; orc×m16 −11.2% vs the anchor) and needs time to
  walk to the anchor-source recipes (100 of 144 late picks in orc×m16).
- **Proposal credit adds little over formula-only.** Formula-only reaches
  nearly the same recipes (G4 fails even with the oracle signal).
- Unlike T50–T53, early-to-late growth is positive in seven of eight cells,
  up to +24.2 pp (p8u×m16). Growth was not a gate on its own and joint
  wins stayed far below 20/24 everywhere.

## Checks

- Replay: seed 1231, all eight cells, byte-identical (`replay/1231.json`).
- Bridge: p1×m13 on T53's seeds 1221–1226 reproduced T53's six raw files byte
  for byte (`bridge/`).
- Counts: 24 audit seeds, 4,032 blind worlds per cell (1,008 late, 785 of them
  with an unfaithful late calibration channel), 6,912 candidate scores per
  cell, 576 support worlds for p1 and 4,608 for p8/p8u, 262,144 oracle worlds.

## What T54 does not show

It is one scalar synthetic fixture with one phase schedule; the m16 menu was
designed after seeing T53. It does not show that carry, proposal credit or
any selector improves itself, generalizes beyond this fixture, or that the
series' mechanism would pass with more support worlds: that would be a new
experiment, and the stop rule forbids re-running T54 with other settings.
No promotion; this is not evidence for recursive self-improvement.

## Note on the instructions

T54 was pre-registered under an earlier version of the scheduled-run
instructions, which did not yet require a LITERATURE.md or a Novelty section;
the frozen PROTOCOL.md is left as committed. Because T54's primary gate
failed, the next run (T55) moves to a different mechanism, as the series'
standing rule requires.
