# Micro Diffusion

[![Python 3](https://img.shields.io/badge/Python-3-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-required-013243.svg?logo=numpy)](https://numpy.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-optional-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![Smoke](https://github.com/Siwoo4985/Micro-Diffusion/actions/workflows/smoke.yml/badge.svg)](https://github.com/Siwoo4985/Micro-Diffusion/actions/workflows/smoke.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

Micro Diffusion trains a character model on first names. Give it `e__a` and it
predicts a distribution over letters at each position. To generate a new name,
the sampler starts with every position masked and fills in the positions it
is most confident about first.

## Run the NumPy example

From the repository root, using Python 3.11 on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=1.19"
python train_minimal.py --seed 7 --samples 5
```

This trains for 5,000 steps and prints five names. Add `--steps 10` for a quick
installation check. At that point the output will mostly be random letters.

## Follow one sample

In [train_minimal.py](./train_minimal.py), start with `add_noise`, `forward`
and `sample`. Here is one possible sequence with padding omitted.

```text
training input    e _ _ a       target    e m m a
generation        _ _ _ _  →  _ m _ _  →  _ m _ a  →  e m _ a  →  e m m a
```

During training, a random timestep determines the probability of masking
each position. The model sees the noisy sequence and the timestep. The loss
covers every original token, including visible letters and padding.

During generation, a cosine schedule determines how many masks to keep.
Halfway through a 12-position sample, six positions are still masked.
The sampler ranks the remaining positions by their highest token probability,
then draws a token for each position it opens. A revealed token stays fixed.
Padding can be drawn too, so the printed name can be shorter than 12 letters.

## Compare the models

[names.txt](./names.txt) contains 32,000 lowercase names. Both NumPy scripts
skip the 21 names longer than 12 characters. The Transformer uses the full file.

| Script | Model | Positions | Training steps |
| --- | --- | ---: | ---: |
| [train_minimal.py](./train_minimal.py) | Two-layer MLP | 12 | 5,000 |
| [train_pure.py](./train_pure.py) | Three-layer MLP with a skip connection | 12 | 5,000 |
| [train.py](./train.py) | Four bidirectional Transformer blocks | 16 | 3,000 |

To watch the masks disappear and compare sampling temperatures, run

```bash
python train_pure.py --seed 7 --samples 5
```

For the Transformer, install PyTorch in the same environment.

```bash
python -m pip install -r requirements.txt
python train.py --seed 7 --samples 5
```

Both demos accept `--no-forward-preview` and `--no-temperature-sweep`.
Use `--help` on any script for the full list of options. A fixed seed helps
compare runs on the same setup. PyTorch results can vary across devices.

Each run trains from scratch. The scripts do not save checkpoints or measure
accuracy on held-out names.

## Tests

Run `python -m unittest -v test_sampling` to check the masking schedule without
training. The Transformer test is skipped when PyTorch is unavailable.

## References

- [D3PM](https://arxiv.org/abs/2107.03006) - Austin et al., 2021
- [Diffusion-LM](https://arxiv.org/abs/2205.14217) - Li et al., 2022
- [MDLM](https://arxiv.org/abs/2406.07524) - Sahoo et al., 2024
- [SimpleDM](https://arxiv.org/abs/2406.04329) - Shi et al., 2024
- [MicroGPT](https://karpathy.github.io/2026/02/12/microgpt/) - Karpathy, inspiration for this project

## License

[MIT](./LICENSE)
