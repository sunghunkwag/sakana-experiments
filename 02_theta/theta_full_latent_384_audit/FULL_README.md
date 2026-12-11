# Theta full latent coordinates
Use Python 3.12 and CPU torch, install dependencies per README.md, then:
```sh
./reproduce_full_latent.sh
python verify_full_results.py
```
Fresh standalone execution pulls official pinned JEPA, CfC and Theta sources and
official ~825 MB Theta weights. The prior locally learned decoder delta (not
the full checkpoint) is attached and hash-checked. The backbone trains only on
the deterministic source split. `--smoke --out full_smoke` runs a short, separate
development stream. See FULL_PROTOCOL.md for the frozen audit and FULL_RESULTS.md
for interpretation. Runtime in summary is loop timing from CPU only.
