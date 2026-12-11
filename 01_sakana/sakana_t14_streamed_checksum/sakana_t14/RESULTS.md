# T14: Checksum passes the all-keys gate
Paired fresh seeds 831–836; 384 histories per load, rail, precision and seed. Results average 4/5-key histories and both writing rules.
 
| Variant | .25 all keys correct | .50 all keys correct | .50 per key |
| --- | ---: | ---: | ---: |
| No extra bits | 78.01% | 58.97% | 86.74% |
| 8-bit checksum | 85.71% | 67.01% | 87.93% |
| 8 extra precision bits | 81.87% | 62.91% | 88.46% |
| Incorrect checksum | 62.33% | 48.89% | 82.02% |
 
At .50: checksum minus no extra bits +8.04 pp, descriptive paired 95% interval +7.51 to +8.49; versus equal-bit precision +4.10 pp (+3.60 to +4.61), both 6/6. It passes the predefined full-history gate but is not better per individual query than eight refinement bits. At .50 the candidate pool contains a correct final assignment in 92.60% of cases, contains some checksum match in 65.61%, and contains a checksum match with correct final answers in 52.15%. Only 50.87% contain the true full write sequence. Better ranking and more reliable proposals are distinct problems. When no digest matches, this implementation falls back to the base search.
 
Toy audit with an overlapping address pair at actual .50 quantization: optimal all-key ceiling 400/448 without digest and 448/448 with digest. Identical-address ceiling 56/448 without and 412/448 with it, so the digest need not eliminate all collisions. This covers an enumerated toy distribution, not a general bound. Combined fixed decoder implementation cost was about 0.19 ms per history (measured with concurrent processes; shared proposal generation/scoring and side variants together). CMM/CTM controls, 5,129 params and 120×32 training examples per fit, achieved under 0.1% all-key accuracy at these held-out loads for either bit source. Both official pinned heads and six file hashes matched; no neural upgrade or RSI is inferred.
