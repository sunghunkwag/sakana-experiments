T53: unlike T52's timing interpolation, change which known-input calibration
sample is acquired and how it is converted into an update. Scalar quadratic.
Each world supplies active sensor x and cheap independent anchor a. Choose
one extra observation: null input to estimate bias, positive sentinel to
estimate sign, or repeat the target. Choose fixed source or use a noisy
pre-observation mode cue. Correction expression is direct, anchor blend or
large-disagreement fallback. Source/combination tokens can be edited and
inherited alongside proxy credit. No actual target used in selection.
Four six-generation phases: stable bias, sign flip, mixed faithful, mixed
with calibration-only unfaithfulness. Paired diagnostic holds target and
sensor fixed while replacing just calibration outputs with faithful ones.
Equal-budget fixed null/sign/target repeat, anchor/sham, ignore, dev-fixed
and random/wipe/formula-only. Candidate compare on separate noisy proxy,
blind 7 worlds/generation. Dev1217–19 (>=5% headroom), audit1221–26 24×8×6.
Narrow gate known-sign vs repeat in flip phase, at least 10% lower loss and
5/6 wins. Meta gate late carry >5% vs all four controls, at least 5/6 wins,
early-to-late carry–wipe gain growth >=3pp. Limit six audit seeds.
