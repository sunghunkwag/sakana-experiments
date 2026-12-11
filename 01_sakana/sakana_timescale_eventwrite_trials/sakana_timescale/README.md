# Sakana CMM × Plastic CTM: T1 and T2
This folder extends the previous exploratory 2×2 pathway experiment using the six exact, hash-verified upstream source files. It does not claim to reproduce the entire Sakana papers. The previous candidate RR did not pass its 5-point gate against MEM.

- T1 compares constant recurrent state write gains with paired distractor stress.
- T2, motivated by T1, tests a fixed signal-aligned write boost against a matched off-cue boost, crossed with presence of plastic feedback.
- protocol.md and protocol_t2.md record the rules fixed prior to each stage. Their matching code and hashes are in frozen*.sha256. These are local recorded protocols, not independently timestamped preregistrations.
- Raw JSONL contains one record per fitted model, including accuracy for both delays and both matched conditions. The execution time is training-only and is not a FLOP measure.
- Each stage uses six fresh paired training/evaluation seeds and six arms, with 3,433 parameters and 80 updates per model. Disabling plastic weight input can save operations; parameters and data are matched, not exact FLOPs across all arms.
- Simulation reads known marked write and query signals. No claimed broad transfer, autonomous learning, cross-session improvement, or general intelligence.

## Re-run
Python 3.12 with CPU torch 2.15.0 and NumPy 2.3.5 was used. Upstream source is **not** included. The script clones two repositories and checks out exact commit IDs; the adapter verifies six Git blob hashes on import. The script uses new output paths:

```sh
./reproduce.sh replay
python3 summarize.py replay/t1
python3 summarize.py --t2 replay/t2
```

Without an input directory, the summaries re-read the included raw data. The timestamp-independent portions of all six T1 rows for seed 701 were reproduced exactly in a separate local execution. This is a reproducibility check, not independent confirmation of a learned effect.

T2 seed 711 also reproduced exactly across all six arms in a separate local execution, excluding timing. `diagnostic.py` deliberately reuses three stage-two seeds, retaining the T2 training code and varying clean evaluation delay and cue position. Fixing the cue at the first position also increases its actual cue–query distance at fixed overall length; this contrast is descriptive and not a clean estimate of the effect of position alone.
