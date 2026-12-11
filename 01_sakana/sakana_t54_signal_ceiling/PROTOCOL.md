# T54 pre-registration: selection-signal ladder and gate ceiling

Scheduled run started 2026-12-11 11:58 KST. This file, `t54.py` and
`reproduce.sh` were frozen (FROZEN.sha256) and committed before any T54
oracle, dev or audit number was computed.

## Question

T50–T53 each passed their narrow mechanism gate 6/6 and failed the meta
gate: rule+proposal-credit carry had to beat wipe, formula-only, random and
the dev-fixed recipe by at least 5% late, with 5/6 joint seed wins and at
least 3 pp early-to-late growth of the carry-over-wipe gain. Growth was
negative every time (T50 −36.78, T51 −12.35, T52 −5.97, T53 −7.00 pp).
T53's late carry-vs-wipe interval spanned zero, and its strongest late
baseline, the independent anchor, was not in the adaptive menu.

T54 asks which of three things binds the meta result:
(a) the gate's ceiling: no menu recipe is 5% better than the dev-fixed
recipe late, so no selector can pass the dev-fixed comparison;
(b) the selection signal: candidates are scored on one support world with a
noisy proxy that is biased late;
(c) the carry mechanism itself.

## Seen before registration (disclosed)

- Per-phase menu means computed from T53's committed audit data (seeds
  1221–1226): the late-phase best menu recipe was Cg (.478), which is also
  T53's dev-fixed recipe; the anchor (.365) was outside the menu. G1 below is
  therefore not a blind prediction for the T53 menu; T54 re-estimates it on
  262,144 disjoint worlds.
- T53's code reproduced its committed dev, audit and summary files byte for
  byte here (Python 3.13.18, numpy 2.5.3).
- While writing the code, T54's p1×m13 path was checked against T53's raw
  files on T53's seeds 1221–1226 (identical bytes), and a structure-only
  smoke test ran on throwaway seeds 901–903 with a 64-world oracle table. No
  loss, gain or gate statistic from those checks was printed or read. No
  other T54 number was computed.

## Fixture

T53's world generator, copied verbatim into `t54.py`: scalar quadratic, 24
generations in four six-generation phases (stable bias, sign flip, mixed
faithful, mixed with calibration-only unfaithfulness). Each generation has
support world i=0 and blind replay worlds i=1..7. Two additions, made after
T53's last random draw so no T53 value changes: an unbiased proxy that uses
the same noise draw with the late bias term removed, and anchor-source
recipes Ad = Ab = Ag = the anchor estimate.

## Design: 4 selection signals × 2 menus = 8 cells

Within a cell, all four adaptive arms see the same signal and spend the same
3 candidate scores per generation.

Selection signal used to score candidates:
- `p1`: T53's signal. One support world, proxy noise sd .34, late bias .30(x−y).
- `p8`: eight support worlds (i = 0, 8..14), same proxy model, mean score.
- `p8u`: the same eight worlds and noise draws, late bias removed.
- `orc`: not deployable. Expected true loss of each recipe for the
  generation's phase, from the oracle table. Diagnostic only; cannot promote.

Menu:
- `m13`: T53's 13 recipes.
- `m16`: m13 plus Ad, Ab, Ag. Adjacency rule unchanged (one-token edits;
  skip is adjacent to every `d` recipe, so also to Ad).

Arms (T53 logic unchanged, all start from Cb): carry (formula plus proposal
credit), formula-only, wipe (restart from Cb every generation), random
proposal. Fixed controls on the same blind worlds: dev-fixed recipe (per
menu), anchor, no update (skip), unadjusted sensor, and the per-phase best
recipe from the oracle table (non-deployable hindsight).

## Seeds and data

- Oracle table: 65,536 worlds per phase, seeds 880000–945535, world index 99.
- Dev 1227–1229: dev-fixed recipe per menu = lowest mean blind loss over all
  24 generations. T53's headroom rule (at least 5%) must hold for both menus
  to open the audit.
- Audit 1231–1254: 24 fresh seeds (T53 used 6). 4,032 blind worlds per
  cell, 1,008 of them late.
- Replay: seed 1231, every cell, byte-identical.
- Bridge: p1×m13 on T53's seeds 1221–1226 must reproduce T53's raw files byte
  for byte.

## Metrics

Late = generations 18–23, early = 0–5. Per cell: late mean blind loss of
each arm and control; carry's relative gain 1 − carry/x; per-seed wins;
paired bootstrap 95% interval of the per-seed late difference (x − carry),
10,000 resamples, generator seed 5419; growth as in T53.

- Signal test (per cell): carry beats wipe late by at least 5% relative, in
  at least 20/24 seeds, and the interval for (wipe − carry) has lower bound
  above zero.
- Credit test (per cell): the same with formula-only in place of wipe.
- Meta gate (per cell): T53's rule scaled to 24 seeds. Carry is at least 5%
  better late than each of wipe, formula-only, random and dev-fixed; joint
  wins at least 20/24; growth at least 3 pp.

## Gates and predictions

- **G1 ceiling** (oracle table). c(M) = 1 − (lowest late expected loss in
  menu M) / (late expected loss of M's dev-fixed recipe). Pass if
  c(m13) < .05 and c(m16) >= .05. Predicted: pass. Blind worlds are i.i.d.
  within a phase and independent of selection, so no selector that applies
  one recipe per generation can beat the menu's best fixed recipe in
  expectation. If c(m13) < .05, T53's meta failure says nothing about carry
  versus dev-fixed.
- **G2 positive control.** Signal test passes in orc×m13. Predicted: pass.
  If it fails, carry shows no late value over wipe even with a perfect
  signal (mechanism-bound) and the ladder below is uninformative.
- **G3 ladder** (primary empirical gate). Signal test passes in p8u×m13 and
  fails in p1×m13. Predicted: pass. Classification, in order:
  G2 fails → mechanism-bound; p1×m13 passes → power-bound (T53's interval
  was a sample-size issue); p8u×m13 passes → signal-bound, with p8×m13
  separating noise (p8 passes) from late proxy bias (p8 fails); otherwise
  signal-bound beyond eight unbiased support worlds.
- **G4 credit.** Credit test passes in orc×m13. Predicted: fail
  (formula-only reaches the same recipes).
- **Promotion.** Meta gate in a deployable cell. Primary cell p8u×m16; all
  six deployable cells reported. Predicted: fail. Orc cells never promote.

## Limits and stop rule

One synthetic fixture (T53's) and one phase schedule. The m16 menu extension
was chosen after seeing T53's results. Eight cells are reported; only the
cells named in G1–G4 and the primary promotion cell carry a decision. Stop
after the 24 audit seeds: no re-runs with other seeds, settings or menus.
This is not a test of recursive self-improvement or general intelligence.

## Upstream

T54 reads and runs no upstream code, so there is no UPSTREAM.json. The
read-only check of the official Sakana HEADs done in earlier runs was not
repeated: this session's GitHub access is limited to this repository.
