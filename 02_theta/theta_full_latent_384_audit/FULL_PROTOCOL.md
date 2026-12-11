# Frozen protocol: unrestricted Theta latent coordinates
Follow up nonlinear.py. All active Theta tokens of one 3x256 prediction head
may adapt independently, no rank basis, no coordinate mask, no clipping per
coordinate and no cumulative restriction. This is the head's latent space,
not the entire hybrid or Theta's own model weights. Use paired raw and tuned
Theta full-space gradient, tuned 8-coordinate positive control, dense and
frozen. Keep the same backbone, initial head, fresh/replay samples, and gain.
Tie the first-order decoded update norm to the proposed dense update norm
on the same current state, so unrestricted cannot win merely by taking a
larger step. For each exact arm choose one unit latent gradient direction
(or unit 8-coordinate direction mapped to a latent direction) and one
one-sided .015-L2 latent probe; divide target update norm by the measured
decoded gain. Isotropic per-step numerical cap .75 L2 (smaller update only);
no component filtering or total movement cap. Record realized norms from
next decode, the spatial cap rate and full coordinate motion.
Train backbone as before, no audit labels in charts/init. Fresh 5411–5422,
72 steps/stream with phases 24 old, 24 hidden shift, 24 return. Score normalized
MSE for first 12 after shift and return. Gate: full tuned at least 5% lower
than both matched 8 and dense with >=9/12 wins each, <=2% worse retention vs
dense. Same observations but not same FLOPs; count forward/backward and time.
No claim about all latent optimization algorithms, AGI, meta-RL or RSI.
