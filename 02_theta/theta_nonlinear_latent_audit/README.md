# Reproduce
Use Python 3.12 and a CPU PyTorch 2.15.0 environment. In a fresh virtual environment:
```sh
python -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
./reproduce_standalone.sh
```
The script downloads exact upstream source and the official Theta checkpoint
(about 825 MB plus preprocessing files). They are deliberately not in the ZIP.
For a quick functionality check, use `./reproduce_standalone.sh --smoke`. It uses
a separate development seed and is not the reported audit.
`result/theta_decoder_delta.pt` is a locally generated output projection delta, not
a complete model: add its `output_weight_delta` to the official model's
`autoencoder.decoder.output_layer.weight`. The program verifies that this actually
changes the decoded weight proposals. The three learned non-audit components use
separate seed ranges described in the source. See PROTOCOL and RESULTS.
