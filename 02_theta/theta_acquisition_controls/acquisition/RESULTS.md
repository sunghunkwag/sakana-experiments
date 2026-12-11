# Same-start acquisition and reversal
Actual Theta 200M checkpoint with exact bundled LAPE as before; fixed 27×384 decoder Jacobian at source coordinates, not nonlinear decoding during online updates. Three seeds with 16 fresh adaptation tasks and separate 24-task stream per seed. Better initial output does not count as learning. In first four episodes, averaged over the 16 reset tasks, independent evaluation mean return minus identically initialized frozen actor:
| Updater | Excess over own frozen start | Mean early return on reversed tasks | Old-task drop from pre-reversal to end | New-regime late return |
|---|---:|---:|---:|---:|
| Dense | +.12951 | -.85362 | -.00116 | -1.11181 |
| PCA rank-6 | +.12618 | -.86137 | .48886 | .38100 |
| Theta rank-6 | +.10248 | -.89652 | .23667 | -.25895 |
| Theta full metric | +.08217 | -.92436 | .95460 | -.27978 |
| Random rank-6 | +.05415 | -.92933 | .22616 | -.35802 |
| Random spectrum-matched full metric | +.03200 | -.94785 | .06848 | -1.11179 |
| Scratch dense, different start | +.22988 | -.03172 | .48151 | .38418 |

Frozen source actor averaged .19815; frozen scratch -.29377 on reset tasks; no online learning in either. On reversed tasks alone frozen source -.96532 vs scratch -.31003. Transfer helped zero-shot overall while imposing a wrong cue in the new regime; a good overall start is not proof of learning to adapt. Dense stream retains old performance largely because it fails to adapt. PCA adapted to reversed tasks while losing .489 mean old-task return. Theta rank-6 modestly ahead of random rank-6, Theta full beats same-spectrum random directions; neither exceeds dense on primary. Theta rank-6 versus dense per seed +.00025, -.01128, -.07007, below the prespecified +.03 and all-three threshold. No escalation to meta training.
1344 planned online training episodes per arm including unused shadow gradients for frozen, 1040 source episodes/seed, evaluation panels shared across arms, three exact Jacobians (81 reverse-mode rows, ~6 sec combined representation-compute time on this machine; not a universal speed claim). The observed gradient varies when the policy visits different states; norm matching is conditional on that arm's gradient, not identical trajectories. CPU raw times logged. Next design: separate the reusable navigation behavior from mutable cue-to-goal binding, and compare with a fixed two-policy/learned-context router under a new reversal stream. Do not call retention a success when acquired new performance is poor.
