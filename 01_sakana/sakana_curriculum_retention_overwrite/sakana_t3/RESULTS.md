# Results: short learning, retention and updating

## T3: short gate passed
24 trained models, six paired seeds, 3,561 parameters, 240 updates and 38,272 sequence-token positions per model. The curriculum and shuffled arm saw the same training batches and differed only in order.

| Training order / secondary decoder feature | Clean nominal 4/8 mean |
| --- | ---: |
| Shuffled / raw recurrence | 52.18% |
| Ordered / raw recurrence | 63.35% |
| Shuffled / directly read long-term state | 73.31% |
| Ordered / directly read long-term state | 92.61% |

Only ordered + LTM passed both criteria: mean >=70% and at least five of six seeds >=65%. It reached 69.76% across clean long delays 32/48, against 22.82% when only pre-query LTM states were swapped across examples. This supports dependence on example-specific LTM in that model; it is not a comparison of long-delay performance against short-failing arms. Descriptive paired main effects were +25.20 pp for LTM readout and +15.23 pp for order across the four-arm factorial.

## T4: retention improved; update criterion failed
Six fresh seeds using the fixed T3 OL recipe produced 88.67% mean short accuracy and passed its replication gate. With identical weights and test sequences, long noisy mean was 72.49% always writing, 74.63% sham hold, and 84.29% when holding after the marked cue had four trace steps. Cue-aligned hold improved on both controls in 6/6 seeds and passed the retention gate. The paired difference versus full writing was +11.80 pp (descriptive paired seed-bootstrap 95% interval +6.95 to +17.56 pp). Unseen overwrite accuracy was 2.21% for the aligned hold and 4.46% for full writing; neither learned overwrite from single-write-only training.

## T5: reopening with overwrite training helps, still no-go
Twelve models, six further fresh paired seeds. Every training batch contained both first-write retention and overwrite examples. The explicit marker is given to all arms; the reopen rule has access to marker timing but not to the answer beyond ordinary inputs. A symbolic last-marker oracle read every correct label for both scenarios, so the task is not an information bottleneck.

| Training / evaluation | Single clean | Single noisy | Double clean | Double noisy |
| --- | ---: | ---: | ---: | ---: |
| Full / full | 39.45% | 25.42% | 31.25% | 21.03% |
| Full / reopen | 78.32% | 63.96% | 31.12% | 26.27% |
| Reopen / full | 16.70% | 14.58% | 17.68% | 17.09% |
| Reopen / reopen | 85.03% | 72.79% | 49.67% | 41.15% |

Noisy overwrite improved by +20.12 pp relative to full/full, but missed 70%, and both noisy metrics exceeded 65% together on only one of six seeds. Fixed rule not promoted. Next bounded experiment should isolate erasure of stale LTM at marked writes from merely reopening the write window and should compare against prior reopening and an off-cue reset. Preregister same compute, old-vs-new output confusion, fresh seeds, and split the report into clean/noisy and learned-vs-oracle performance.

42 fitted models in these three stages. No task evaluates recursive improvement, learning the routing rule, or cross-domain transfer. Do not treat the findings as evidence of singularity.
