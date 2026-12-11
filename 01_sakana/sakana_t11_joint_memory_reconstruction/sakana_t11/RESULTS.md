# T11: Joint reconstruction improves recall at a compute cost
Compared on the same frozen memory states, write-key chronology and all queried keys. Aggregates below average 4/5-key trials and both global- and delta-write states. Six fresh paired seeds, 384 histories per test cardinality and seed. Same histories in both numeric modes.
 
| Decoder | Float32 all keys correct | Int8 all keys correct | Int8 per key |
|---|---:|---:|---:|
| Joint discrete reconstruction | 91.13% | 77.50% | 94.14% |
| Independent regularized linear inversion | 79.10% | 67.35% | 92.11% |
| Direct key projection | 35.85% | 30.54% | 77.90% |
| Joint, swap addresses for earlier writes | 51.09% | 46.26% | 83.80% |
| Fitted CMM/CTM wrapper, matched input | 0.12% | 0.11% | 33.02% |
 
Int8 joint-vs-ridge full-history gain +10.15 pp (descriptive six-seed bootstrap 95% +8.95 to +11.40 pp, 6/6 wins); per-key gains +1.49 pp global and +2.57 pp delta. It passes the predeclared gate. Untouched per-key gain +3.25 pp; overwritten gain +0.37 pp (−0.16 to +1.01 pp). Joint decoding took about 0.043 ms per history versus 0.002 ms for independent inversion in the concurrent measurement, excluding shared coefficient construction; more than 20× in this isolated measure. No neural upgrade is established. The small supervised CMM decoder received the same numbers and metadata but was not competitive under its budget (5,129 parameters, 200 updates, 6,400 training histories per fit). Official CMM/Plastic CTM HEAD and source-blob checks matched the pinned sources.
 
Fixed toy collision audit: overlapping-address delta was uniquely identifiable at exact precision in 448/448 histories, but the tested signed-int8 grid reduces the ceiling to 400/448; identical-address delta is limited to 56/448 at either precision. With identical addresses global decay can encode timing in amplitudes; its canonical ceiling falls from 448/448 to 280/448 after that same quantization. These are finite toy-distribution bounds, not main-task universal ceilings.
 
Next: test allocating the expensive read to a minority of difficult histories using only available read confidence, versus random or fixed scheduling at the same budget. This result is a structured memory decoder on synthetic tasks with counted retained metadata, not recursive self-improvement.
