# Exact Layerwise Pruning for Long-Prompt, Short-Answer Training

[Paper PDF](sft-live-paper.pdf) · [LaTeX source](paper.tex) · [Evaluation radar](sft-live-radar.png)

This project examines how to skip computation that cannot affect response-supervised training. The CPU experiments use a small byte-level Transformer without dropout or padding. The package contains scripts, input data, two benchmark runs, and Lean verification.

## Reproduce the checks

The recorded environment uses Python 3.12.3, PyTorch 2.12.0 CPU, and Lean 4.24.0.

```sh
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -c "import gzip; from pathlib import Path; Path('shakespeare.txt').write_bytes(gzip.decompress(Path('shakespeare.txt.gz').read_bytes()))"
lean Supervision.lean
python check.py
python benchmark.py --shakespeare shakespeare.txt --instructions alpaca-fixture.json --output reproduced.json
```

`results-first.json` and `results-repeat.json` contain per-step times, objectives, gradient comparisons, and final parameter differences. Each run uses the same initialization, data order, and seed. CPU timing can vary by machine. See `verification.txt` for the local checks and `plan-and-review.md` for the study plan and evaluation.

## Data provenance

- `shakespeare.txt.gz` contains the original [Tiny Shakespeare text](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) compressed without changing its contents. The uncompressed SHA-256 is `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
- `alpaca-fixture.json` contains the first 20 eligible examples in [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) source order, subject to the length criteria in the paper. `source_row` is the zero-based source index. The data are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The fixture SHA-256 is `f05171fd617be46a6ebadb1d24321f92dd429970748068d467b2682a65021f89`.

Compile the manuscript with `tectonic paper.tex`.
