# T55 pre-registration: lineage-learned stepping-stone axes for emergent computation

Scheduled run started 2026-12-11 19:53 KST. This file, `t55.py` and `reproduce.sh` were frozen
(FROZEN.sha256) and committed before any T55 search, validation or test number was computed.

## Why a new mechanism

T54 failed its primary gate (G3), so under the series' standing rule this run tries a different,
emergent mechanism rather than a tweak. T50 to T54 all selected among human-designed estimator
recipes; T54 showed that the menu's ceiling and the local search over it were what bound the
result. T55 drops human-designed menus twice over. The solution is a cellular-automaton rule: a
128-bit local table whose global computation emerges from local updates and is not designed by
anyone. And the search's own representation, the space in which it keeps diverse stepping stones,
is invented by the system from its own lineage instead of being chosen by a person.

## Question

Does a quality-diversity search whose descriptor axes are learned from its own lineage (which
behaviours of parents predict that their offspring improve) find rules that solve the density
classification task better, on held-out configurations and on larger lattices, than a standard
genetic algorithm, than the same search with axes learned without supervision, and than random
search, at the same number of cell updates?

## Fixture

* Density classification task (DCT): binary cellular automaton, radius 3, ring. A rule is correct
  on an initial configuration (IC) if after T steps every cell equals the IC's majority bit
  (lattices have odd size, so there are no ties).
* Training lattice N = 79, T = 2N = 158. Fitness: 96 ICs fixed per seed, number of ones uniform on
  0..79 (the training distribution of Crutchfield, Mitchell and Das). Validation: 1,024 more such
  ICs fixed per seed, used only to choose each arm's final rule among its 10 best distinct rules by
  fitness.
* Held-out test, the same configurations for every rule: **P149**, 5,000 ICs with every cell one
  with probability 1/2 at N = 149, T = 298 (the standard performance measure, much harder than the
  training distribution); **P599**, 1,000 such ICs at N = 599, T = 1198 (generalization to a lattice
  7.6 times the training size). Test generator seeds 7149 and 7599.
* References with no search: the Gacs-Kurdyumov-Levin rule (GKL) and the local majority rule.

## Arms (equal compute)

Every search may run 6,000 x 96 = 576,000 training configurations (N = 79, T = 158). The QD arms
also run 8 probe configurations per rule, so they evaluate 6000 x 96 / 104 = 5,538 rules.

* `ga`: initial 100 rules with lambda uniform; each batch of 80 offspring has two parents drawn
  from the 20 best distinct rules, single-point crossover and exactly two mutated bits (the
  original used a per-bit rate of 0.016, about two bits). Elites are kept.
* `rs`: rules with lambda uniform, no use of experience (the no-learning control).
* `qd_pca`: MAP-Elites on a 12 x 12 grid. A rule's behaviour vector is the block density (6 blocks)
  of each of 8 fixed probe ICs (12 to 67 ones of 79) at steps 8, 16, 32, 64 and 158: 240 values.
  The two axes are the first two whitened principal components of all behaviours seen, refitted
  every 10 batches (the archive is rebuilt from every rule evaluated so far). Parents are drawn
  uniformly from occupied cells; variation as in `ga`. This is the published AURORA idea and is
  the ablation of the learned axis.
* `qd_ll` (mechanism under test): as `qd_pca`, except that axis 1 is learned from the lineage.
  Every offspring adds a record: its parents' mean behaviour and its fitness gain over its
  parents' mean fitness. At each refit, once 200 records exist, a ridge regression (penalty 1) on
  the 16 whitened principal coordinates gives the direction of parental behaviour that predicts
  offspring improvement; it becomes axis 1, and axis 2 is the first principal direction made
  orthogonal to it. The archive therefore keeps the best rule at each level of predicted
  evolvability and each level of the main remaining variation.
* At each checkpoint (1,000, 2,000, 4,000 and 6,000 evaluation-equivalents, i.e. that many times
  96 configurations) every arm's 10 best distinct rules by fitness are validated and the best is
  tested.

## Seeds and data

Search seeds 5501 to 5510; a seed fixes the fitness, validation and probe ICs, shared by all arms
(paired comparisons). 40 searches. Replay: `qd_ll` seed 5501 run again into `replay/`, byte-identical.

## Metrics and gates (at 6,000)

Paired by seed, d = P149(qd_ll) - P149(other arm). Bootstrap: 10,000 resamples of the 10 seeds,
generator seed 5519, 95% interval of the mean.

* **G1 (mechanism beats the strongest simple baseline):** mean d against `ga` at least +0.02, the
  interval's lower bound above 0, and `qd_ll` at least as good as `ga` in at least 7 of 10 seeds.
* **G2 (the lineage-learned axis matters):** mean d against `qd_pca` at least +0.01 and the
  interval's lower bound above 0.
* **Pass = G1 and G2.** Predicted: G1 fails (at this budget a GA exploits fitness directly), G2
  uncertain.
* Reported without a decision: P149 at every checkpoint and how qd_ll - ga changes with the budget;
  P599; `rs`; GKL and local majority; training fitness and validation accuracy of the chosen
  rules; archive sizes; how many refits used the learned axis.

## Seen before registration (disclosed)

* Simulator check: GKL on 2,000 random ICs at N = 149 (generator seed 1, not a test seed) scored
  0.824; the literature commonly reports about 0.816 for GKL on 10,000 ICs.
* A structure-only smoke run of all four arms on throwaway seed 901 with a 600-evaluation budget
  printed evaluation counts, archive sizes, refit counts and timing; no fitness, validation or
  test value of any searched rule was printed.
* Timing of the simulator on random rule tables.

## Limits and stop rule

One task, one rule family (binary, radius 3), ten seeds, and a budget of about one sixth of the cell
updates of one run of Crutchfield, Mitchell and Das (who used N = 149, 100 generations of 100
rules and 100 fresh ICs per generation). Fitness ICs are fixed per seed rather than redrawn every
generation, because an archive needs comparable fitness; this applies to every arm. Stop after the
40 searches: no re-runs with other settings. This is not a test of recursive self-improvement or
of general intelligence.

## Upstream

T55 reads and runs no upstream code; there is no UPSTREAM.json. Its closest Sakana work, ASAL
(Kumar et al.), is cited in LITERATURE.md and not executed.

## Novelty

**Earlier approaches in this series, one line each.** T1-T2 write timescales and event writes;
T3-T5 short learning, retention and overwrite; T6 cue-aligned partial reset; T7 context-inferred
writes; T8 query routing; T9 key-value binding; T10 local error update; T11 joint memory
reconstruction; T12 learned compute allocator; T13 learned address codebook; T14 streamed
checksum; T15 one-bit questions; T16 carry vs wipe of improvement experience; T17
residual-conditioned transfer; T18 paid reread; T19 current diagnostics; T20 scalar allocation;
T21 update-rule inheritance; T22 paired edit credit; T23 rule-fragment grafts; T24 state-routed
updates; T25 auxiliary objectives; T26 failure attribution; T27 counterexample preflight; T28
residual curriculum; T29 counterfactual distillation; T30 one-bit rules; T31 temporal credit; T32
signed group updates; T33 semantic edits; T34 reversible updates; T35 parallel hypotheses; T36
ordinal updates; T37 view agreement; T38 null signals; T39 measurement intervention; T40 signed
coordinate transport; T41 action-disagreement probe; T42 common descent; T43 residual hypothesis;
T44 directional objective; T45 update circuit; T46 order and momentum; T47 momentum provenance;
T48 pending momentum; T49 shadow validation; T50 nuisance projection; T51 paired counterexamples;
T52 temporal bracket; T53 calibration choice; T54 selection-signal ladder and gate ceiling. Rule
exploration: R0-R2 bounded recursive controller, R3 evolved expressions with an inherited mutation
profile, rule binding, hidden-rule audit. Theta audits: continual, transfer and meta-RL with Theta
200M and JEPA-CfC latents. In the sibling repository (rsi-metaforge-core): CEM-learned
constructive policies, version-record tuning, vector-machine programs, library learning on list
tasks (RSI-3, RSI-5), expert iteration in proof search, LLM-written learners, self-models, evolved
views with a library, a goal-free learning-progress engine. None used cellular automata,
quality-diversity archives or learned descriptor spaces.

**Closest published work** (LITERATURE.md): AURORA (Cully 2019), which learns descriptors without
supervision by PCA or an autoencoder of the archive's own behaviour data, refitted periodically:
`qd_pca` is this idea. Evolvability search (Mengistu, Lehman and Clune 2016), which selects
individuals whose offspring are behaviourally diverse, measured by sampling offspring. ASAL (Kumar
et al. 2024), which uses foundation-model embeddings to search and illuminate artificial-life
substrates. Crutchfield, Mitchell and Das (1998, arXiv adap-org/9809001), the GA and the measures for
the DCT.

**What is new here,** as far as the search could check: the descriptor axes are fitted, online,
to the search's own lineage records so that one axis is the parental behaviour that predicts
offspring improvement; the archive thereby spreads stepping stones along a direction the system
learned is evolvability-relevant, without sampling extra offspring and without a hand-chosen
descriptor; and it is tested on an emergent-computation task with held-out ICs and a larger
lattice at equal cell updates. No published method with this combination was found.
