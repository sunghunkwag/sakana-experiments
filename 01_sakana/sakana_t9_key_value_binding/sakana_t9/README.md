# T9: Supplying a key/value association at write time

The actual fitted core uses the pinned Sakana CMM updater and Plastic CTM-derived components (plastic feedback off) with T8's core wrapper and query-conditioned reader. T9 puts a separate fixed 32-coordinate association state alongside it in all fitted arms, as a controlled test of explicit binding. This is not an upstream Sakana result. The case-by-case final predictions are in raw/, and summary.json is derived by summarize.py. All decision criteria were fixed before the held-out runs, in PROTOCOL.md and FROZEN.sha256.

Run with Python 3.12 and PyTorch CPU 2.15.0. Use ./reproduce.sh, or specify UPSTREAM containing cmm/ and plastic/ checkout directories at the commits in UPSTREAM.json. The source verifications run before fitting. Evaluate the packaged data without dependencies via python3 summarize.py raw.

The fixed comparator uses the same binding state and direct linear unbinding but no CMM read or trained parameters. The exact dictionary is only a task solvability check. Raw rows include legitimate queried keys, final value, initial value, and overwrite flags; retained exact values may be nonunique. A wrong prediction may therefore count as both another valid key's live value and the queried key's stale value. This is not a test of spontaneous association discovery or self-improvement.
