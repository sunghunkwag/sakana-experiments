# Official Theta 200M: continued-learning follow-up
This time we did load the published checkpoint: [Theta 200M](https://huggingface.co/weightspacelabs/theta-200M/tree/1ca50ef01360affdefa2f704371f9d51ba7291d8). Uses the official encoder and decoder from [Theta code revision](https://github.com/weightspacelabs/theta/tree/7953fb4206bb00522661e397c56a4da22c9bd74d) and bundled exact LAPE entry, not a substitute or approximated LAPE. Pinning dependencies: Python 3.12, PyTorch 2.15.0+cpu as available in the test environment, NumPy 2.3.5, transformers 4.57.6, diffusers 0.36.0, safetensors 0.8.0, huggingface-hub 0.36.2. A US-hosted checkpoint was downloaded and the actual effective tensor and gradient path verified. No external writes. The first launch exposed a Transformers default-config issue; before any simulation score was generated, passed the unchanged checkpoint configuration explicitly (recorded pre-compatibility file hash). It is a loader compatibility adaptation only, not a model weight modification.

## Design
- As the exact LAPE index does not contain a 3-by-9 custom actor, represent the same actor as a 3-by-256 readout with 247 inactive observation columns and a supported classifier key. Only the first nine columns ever influence logits.
- Primary: use actual frozen encoder/decoder evaluations to form a local rank-6 tangent at the source policy; compare with rank-6 PCA using the same source inputs and initial weights. This is a cached *linearization of the pretrained decoder*, not nonlinear decoding at every step. Same 3 seeds x 24 new tasks x 20 learning episodes, same online allowance, separately equal Q training budget; offline representation construction is more expensive for Theta.
- Secondary: on 12 new tasks (2 seeds x 6) with independent restarts and 4 episodes each, use the actual decoder and differentiate through it on every update. Anchor with source+decode(z)-decode(z0) so PCA and Theta start at the same policy despite reconstruction errors; compare this separately from raw decoder weights. Sequential test does not use hidden env labels for training, only rewards.
- Read `PROTOCOL.md` and `raw/summary.json`. Higher is better for returns; lower for forgetting.

| Method | Return @4 | Return @20 | Shift return @20 | Forgetting |
|---|---:|---:|---:|---:|
| Dense update | 1.38972 | 1.40848 | .49123 | .00892 |
| Fixed PCA | 1.39350 | 1.40525 | .49385 | .00817 |
| Theta tangent | 1.38834 | 1.39994 | .49218 | .01738 |
| PCA with meta-Q | 1.39083 | 1.40718 | .49221 | .00821 |
| Theta with meta-Q | 1.38448 | 1.40058 | .49152 | .00466 |
| Theta meta-state shuffled | 1.38967 | 1.40423 | .49058 | .00973 |

Theta tangent won 1/3 individual seeds against PCA after 20 episodes. Theta meta-Q lost to shuffled state overall. Despite a smaller forgetting measure within the Theta meta arm, its lower primary score and tiny forgetting floor do not demonstrate retention gains. The true decoder-gradient secondary endpoint was 1.70368 versus 1.73013 (PCA); not equivalent to a full meta-RL test. Direct decoder active-weight relative errors were 0.7113, 0.6294, 0.6747, so raw reconstruction is not a safe drop-in. The evidence favors PCA/dense on this small encoding. These synthetic environments do not establish that the checkpoint will fail on supported larger tasks.
Checkpoint is not packed; use `./reproduce.sh` after installing dependencies. It will fetch the pinned files and verify their hashes. Full audit and raw outputs are bundled.
