# T55 literature scan (2026-12-11)

Scanned by the scheduled run on 2026-12-11 (about 11:00 to 12:20 UTC) with a web search tool and
page fetches. arXiv's listing pages were not browsed; recent papers (the last two weeks and
earlier) were found through web search and read on their abstract or HTML pages. The previous run
(T54's pre-registration, 2026-12-11 02:58 UTC) recorded no scan. Only papers that bear on this run's
idea are kept, summarized in this file's own words.

## Queries and sources

| Date (UTC) | Query or source | Kept |
|---|---|---|
| 2026-12-11 | "arXiv December 2026 recursive self-improvement algorithm" | Surina et al. 2026 |
| 2026-12-11 | "arXiv 2026 open-ended algorithm discovery self-invented representations" | Cao and Yang 2026 |
| 2026-12-11 | "arXiv 2026 Darwin Godel Machine self-modifying agent follow-up" | (background only) |
| 2026-12-11 | "arxiv 2612 meta-learning learned update rule continual learning December 2026" (extended) | none relevant |
| 2026-12-11 | "arxiv 2612 program synthesis library learning invented abstractions 2026" (extended) | none relevant |
| 2026-12-11 | "Sakana AI new paper November December 2026" | none relevant |
| 2026-12-11 | "agent economy royalties creators earn share of offspring profits credit assignment evolutionary self-improvement" | Baum and Durdanovic 2000; Qi et al. 2026 (a rejected idea, see below) |
| 2026-12-11 | "quality-diversity learned behaviour descriptors cellular automata density classification novelty search" | Cully 2019 |
| 2026-12-11 | "novelty search evolving cellular automata density classification task majority problem stepping stones" | Crutchfield, Mitchell and Das 1998 |
| 2026-12-11 | "quality-diversity behavior descriptor learned to predict offspring fitness improvement evolvability-aligned descriptors" | Mengistu, Lehman and Clune 2016 |
| 2026-12-11 | "Automating the Search for Artificial Life with Foundation Models ASAL arXiv Kumar Sakana" | Kumar et al. 2024 |
| 2026-12-11 | "arXiv December 2026 quality-diversity open-endedness cellular automata neural cellular automata" (extended) | none newer than two weeks |

## Papers used

* **Crutchfield, J. P., Mitchell, M., and Das, R. (1998). The Evolutionary Design of Collective
  Computation in Cellular Automata.** arXiv adap-org/9809001. https://arxiv.org/abs/adap-org/9809001
  — the GA that `ga` follows (100 rules, 20 elites, crossover, about two mutated bits, ICs with
  uniformly distributed density) and the performance measure on unbiased ICs at N = 149, 599 and
  999. Their best evolved radius-3 rules reach about 0.77 at N = 149; block-expanding rules about
  0.66. T55 runs the same task with a smaller budget and adds learned-descriptor arms.
* **Cully, A. (2019). Autonomous skill discovery with Quality-Diversity and Unsupervised
  Descriptors (AURORA).** GECCO 2019; arXiv 1905.11874. https://arxiv.org/abs/1905.11874 — learns
  behaviour descriptors without supervision (PCA or an autoencoder of the behaviour data) and
  refits them on the growing archive. `qd_pca` is this idea; T55's mechanism replaces the
  unsupervised first axis by one fitted to the search's own lineage. *Closest prior work.*
* **Mengistu, H., Lehman, J., and Clune, J. (2016). Evolvability Search: Directly Selecting for
  Evolvability in order to Study and Produce It.** GECCO 2016, pp. 141-148.
  https://pure.itu.dk/en/publications/evolvability-search-directly-selecting-for-evolvability-in-order-/
  — estimates each individual's evolvability by sampling its offspring and selects for it. T55 does
  not sample extra offspring: it regresses the offspring improvement already observed onto the
  parents' behaviour and uses the result as a descriptor axis, not as the selection objective.
* **Kumar, A., Lu, C., Kirsch, L., Tang, Y., Stanley, K. O., Isola, P., and Ha, D. (2024).
  Automating the Search for Artificial Life with Foundation Models (ASAL).** arXiv 2412.17799.
  https://arxiv.org/abs/2412.17799 — searches and illuminates artificial-life substrates using
  vision-language foundation models to describe what a simulation does. T55 uses no foundation
  model: its descriptor space is learned on the CPU from the search's own records, and its target is
  a computation with a held-out score, not open-ended novelty.
* **Cao, Y., and Yang, H. (2026). Beyond Fixed Representations: The Vocabulary and Verifier Gaps in
  Open-Ended AI.** arXiv 2607.09560. https://arxiv.org/abs/2607.09560 — argues that open-ended
  systems need to invent their own representational primitives and need ways to judge them whose
  payoff only appears later. T55's learned axis is a small case: a representation of the search
  space judged by the later improvement of offspring.
* **Surina, A., Foster, T., Kirsch, L., and Hughes, E. (2026). Waiting for Gödel: Do Self-Improving
  Agents Improve at Improving?** arXiv 2612.06167 (3 December 2026).
  https://arxiv.org/abs/2612.06167 — rising scores of self-modifying agents do not show that they
  get better at making improvements; evolved editors did not consistently beat initial ones. It is
  the standard against which a "self-improving" claim in this series would be read; T55 makes no
  such claim.

## Considered and rejected for this run

* **Baum, E. B., and Durdanovic, I. (2000). Evolution of Cooperative Problem Solving in an
  Artificial Economy (Hayek).** Neural Computation 12.
  https://gwern.net/doc/reinforcement-learning/model-free/2000-baum.pdf — in Hayek, agents that
  create new agents take a share of their profit. A "royalty" credit for creators of improvements
  was considered for T55 and dropped: it is published here.
* **Qi, Z., et al. (2026). Economy of Minds: Emerging Multi-Agent Intelligence with Economic
  Interactions.** arXiv 2606.02859. https://arxiv.org/abs/2606.02859 — a Hayek-style economy of LLM
  agents with auction, wealth and mutation of wealthy agents; also a reason not to use economies as
  T55's new mechanism.

## Closest prior work

AURORA (unsupervised, periodically refitted descriptors) and evolvability search (selection for
offspring diversity). No paper found fits quality-diversity descriptor axes to the observed
improvement of offspring over parents, or applies learned-descriptor QD to the density
classification task.
