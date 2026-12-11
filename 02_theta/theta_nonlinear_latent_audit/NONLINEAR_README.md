# Actual nonlinear, per-step Theta latent optimization
Follow the CPU Python dependencies in README.md, then run:
```sh
./reproduce_nonlinear.sh
```
First run downloads the prior official source pins and official ~825 MB Theta
200M checkpoint. The ZIP includes our fixed, previously learned decoder delta
and its hash, not the official checkpoint. The JEPA/CfC backbone is reconstructed
from the original source seeds at every run. Results are written to
`nonlinear_result`. For a separate six-step functionality check, use
`--smoke --out nonlinear_smoke`. It is not part of the held-out audit.
`NONLINEAR_PROTOCOL.md` lists the cutoff, sample budget and controls frozen
before evaluation. `NONLINEAR_RESULTS.md` interprets the audit.
