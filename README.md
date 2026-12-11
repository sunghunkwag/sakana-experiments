# sakana-experiments

Reproduction bundles for a series of small synthetic-task experiments: the Sakana T-series (T1–T55), Theta continual-learning and meta-RL audits, and bounded rule-exploration runs.

These are synthetic-task experiments. They do not demonstrate general intelligence or recursive self-improvement.

Independent work, not affiliated with Sakana AI. Runs that build on upstream Sakana open-source code read pinned upstream commits read-only; see each run's `UPSTREAM.json` and `OFFICIAL_HEADS.txt`.

## Layout

- `01_sakana/` — early experiment groups (T1–T5, packaged separately) and the individual runs T6–T55.
- `02_theta/` — Theta continual learning, transfer and meta-RL; JEPA–CfC coupling and latent-space audits. The full official Theta checkpoints are not included because of their size; each audit documents the official download and version check, and includes the locally generated weight deltas.
- `03_rule_exploration/` — bounded rule search and inheritance runs.
- `00_README_ko.md` — the original Korean overview of the bundle.
- `ORIGINAL_ZIP_SHA256SUMS.txt` — SHA-256 hashes of the 60 per-experiment ZIP archives this repository was unpacked from. The archives themselves are not stored here.

Each run folder holds its code, raw results, protocol, frozen hashes and, where available, a reproduction script (`reproduce.sh`).

## Latest findings

- **T55** (`01_sakana/sakana_t55_lineage_axes/`): pre-registered, results pending. A new mechanism after T54's failed gate: a quality-diversity search for cellular-automaton rules (density classification) whose descriptor axes are learned from its own lineage records, against a genetic algorithm, the same search with unsupervised axes, and random search at equal cell updates; held-out configurations at N = 149 and N = 599.
- **T54** (`01_sakana/sakana_t54_signal_ceiling/`): primary gate **failed**; classification "signal-bound beyond eight unbiased support worlds". In T53's 13-recipe menu the dev-fixed recipe is already the best late recipe (ceiling 0.0% on 262,144 oracle worlds), so T50–T53's comparison with it was unwinnable. With a perfect (non-deployable) signal, carry beats wipe late by 23.4% (21/24 seeds); with eight unbiased support worlds by 19.2% but in only 18/24 seeds (20 required); with T53's one-world proxy by −1.7%. Even with the perfect signal, carry stays 6.3% above the best fixed recipe. No promotion; not evidence for RSI.
- **T53** (`01_sakana/sakana_t53_calibration_choice/`): calibration helps only when it probes the mechanism that will be used. Late carry vs. wipe: +5.65% relative, paired bootstrap CI [−0.18941, +0.28751]; 0/6 joint, growth −7.00 pp. No promotion; not evidence for RSI.
- **T52**: after returning to the original condition, a real change and interference that produce the same observation still could not be told apart.
- **JEPA–CfC–Theta, 384-dim latent**: error right after a task switch 0.447 (8-dim latent 0.444; plain update 0.400). Lower is better.

## Reproducing

- Each run folder documents its own procedure (`PROTOCOL.md`, `README.md`, `reproduce.sh`).
- The Theta audits were run with Python 3.12 and torch 2.15.0; their pinned package versions are in each audit's `requirements.txt`.

## Continuing the series

New experiments are added as new folders (T54, T55, …) and committed directly to `main`. Earlier run folders are not modified. The series stopped after T54 by the owner's decision of 2026-12-11.

---

Intelligence Research Project
