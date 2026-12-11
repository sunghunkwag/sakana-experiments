# T8: Query-dependent weighting did not rescue binding
Six paired seeds, 12 separately fitted neural models. Each had 5,129 parameters, 360 optimizer updates, and 276,480 training input positions. Each test load has 512 histories, queried once at each present key. All neural tests use the same recurrent dimensions and training examples. The pinned Sakana repositories' HEADs and all six source blobs were verified.
 
| Readout | 3 keys | 4 keys | 5 keys | 4/5 macro |
|---|---:|---:|---:|---:|
| Query-conditioned slot weighting | 32.75% | 24.23% | 19.97% | 22.10% |
| Uniform slots; query-conditioned decoder | 32.29% | 24.14% | 19.93% | 22.03% |
| Wrong query for weighting only | 32.80% | 24.08% | 19.82% | 21.95% |
| Copy last write | 33.33% | 25.00% | 20.00% | 22.50% |
| Exact dictionary | 100% | 100% | 100% | 100% |
 
OOD improvement over the separately fitted uniform baseline: +0.064 pp (descriptive paired bootstrap 95% interval −0.286 to +0.425 pp; 4/6 paired wins). Improvement over mismatched query-to-slot weighting: +0.145 pp; paired wins 2/6. No seed passed the 70% 3-key prerequisite; no-go. For 4/5 keys the trained routing arm never answered all keys correctly for the same held-out history. For 4 keys it returned another stored value 73.01% of the time and an out-of-history value only 2.76%; for 5 keys the corresponding rates were 78.93% and 1.10%. The reads can retrieve stored-looking content, but the trained system did not reliably associate values with the queried keys. This is a behavioral result; it does not prove where the association information was lost. An exploratory position breakdown found last-write queries better than interior ones (4 keys: 34.90% last, 18.39% and 17.90% inside). Rounded values here do not affect the predefined gate.
 
Next falsification: change how the write represents an association, not another read-weight tune. Hold the reader fixed and contrast a key-conditioned write or explicit distributed key/value binding with a same-size unbound/scrambled write. Use positional/slot permutation and a simple fixed binding baseline to test mechanism and avoid crediting the model for structure injected by the experimenter.
