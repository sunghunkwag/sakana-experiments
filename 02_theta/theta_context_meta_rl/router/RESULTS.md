# Official Theta head with continual/context learning and meta-RL
Actual pretrained Theta 200M checkpoint (pin and checksums in CHECKPOINT.sha256), exact built-in LAPE on the complete 3×256 classifier. The first layer is a seeded frozen nonlinear feature layer; all 768 classifier weights participate. Theta's frozen encoder/decoder creates a rank-eight finite-difference update basis; the expensive decoder is not run during continual learning. Three seeds; 24 tasks per seed in the planned stream, 14 learning episodes each. Before any audit case, fixed architecture, objective, seed ranges and gates. Primary outcome: mean post-update reversal episodic reward (higher better). Old before versus after measured with exactly the same replay conditions.

| Method | Reversal reward after 4 | Reversal reward after 14 | Old before → after |
|---|---:|---:|---:|
| Same-start no update | -.8471 | -.8377 | 1.0209 → 1.0209 |
| Global dense | -1.0186 | -.9705 | 1.6959 → 1.5740 |
| Source PCA | -1.0527 | -1.0586 | 1.6978 → 1.5809 |
| Decoder-derived Theta | -.9491 | -.9451 | 1.5246 → 1.4228 |
| Random rank 8 | -.8476 | -.8432 | 1.0788 → 1.0781 |
| Context-local adapter | .9794 | 1.2536 | 1.8148 → 1.8148 |
| Meta-Q with Theta | -.8844 | -.7778 | 1.7085 → 1.5217 |
| Meta-Q with Theta, shuffled state | -.9789 | -.9455 | 1.6780 → 1.4511 |

Theta fixed beats PCA in all three seeds, but loses to random rank 8 in two, pooled dense slightly worse, and loses to the fixed no-update actor. Meta-Q beats shuffled-state pooled but loses to fixed adapter in every seed (paired deficits 1.476, 2.319, 2.299). No experimental promotion of the actual checkpoint-based updater or meta-controller. Transferred initialization first-task return 1.519 versus scratch 1.380 before learning; this difference is not an acquisition claim. Relative raw reconstruction error .641–.761 (not explanation for outcome: all methods share original initial actor). The adapter adds tiny context/cue-specific offsets instead of rewriting the shared head, so old context remains unchanged between bracketed evaluations by construction. Its per-update scale is not calibrated to equal induced logit changes versus the other methods; do not claim the whole difference is causal from isolation alone. Both context labels are supplied by the simulator, not inferred. Next confirm the adapter result with logit-step matching, and inject noisy and withheld context markers while comparing against reset/replay and fixed routing. More complicated models require an independent gate on both reacquisition and retention.

Cost: 1,008 audit learning episodes/arm across three seeds (frozen arm shadows same exposures). Per seed 648 source episodes and 810 meta episodes per controller including one terminal-credit episode per task. Theta representation adds 17 per-actor encodes + 17 decodes/seed; rank 8 likelihood not evidence of inherent bottleneck. Each evaluation uses separate common random streams, not identical on-policy trajectories. See raw per-seed and per-task outcomes.
