# `ml/` — CRNN-CTC Morse (CW) decoder pipeline

Training & evaluation pipeline for the `crnn_pure_rust` decoder, engineered for
exact numerical parity with a pure-Rust inference engine.  See `FORMAT.md` for
the export byte layout and the forward-pass / GRU contract.

## Layout

| file | purpose |
|------|---------|
| `spec.py` | canonical audio front-end, vocabulary, ITU Morse table, CTC decode, streaming stitch |
| `model.py` | `CwCrnnCtc` (training, BN) + `CwCrnnCtcFolded` (inference) |
| `synth.py` | synthetic 2 m CW/SSB/FM(MCW) generator + `SynthDataset` |
| `train.py` | training (CTCLoss, AdamW, cosine+Warmup, AMP, SpecAugment, buckets) |
| `eval.py`  | WAV/FLAC decoding, CER/WER/RTF against a manifest |
| `benchmark.py` | reproducible benchmark: validation buckets, training-distribution holdout, SNR sweep, real recordings |
| `export.py` | BatchNorm folding + `smore_cw_v1.bin` export/import + parity fixture |
| `metrics.py` | CER / WER / Levenshtein |
| `FORMAT.md` | the binary format and numerical contract |
| `fixtures/` | deterministic parity fixture for the Rust engine |

## Setup (CPU, with `uv`)

```sh
cd ml
uv venv .venv --python 3.11   # >=3.11 works (3.12/3.13/3.14 too)
uv pip install --python .venv/bin/python torch numpy scipy soundfile
# (on a CUDA host, replace the torch line with:
#   uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128)
uv pip install --python .venv/bin/python -e .
```

## Smoke test

```sh
.venv/bin/python -m ml.train --out runs/smoke --max-steps 20 --batch-size 4 \
    --steps-per-epoch 20 --num-workers 0 --epochs 1
```

## Train / eval / export

```sh
python -m ml.train --out runs/train --epochs 50 --batch-size 32 --device cuda
python -m ml.eval runs/train/best_smore_cw_v1.bin manifest.json --device cpu
python -m ml.export runs/train/checkpoint_best.pt smore_cw_v1.bin --dtype f32
python -m ml.benchmark models/smore_cw_v1.bin   # run from the repository root
```

A manifest is a JSON list of `{"audio": "path/to.wav", "text": "CQ DE K1ABC"}`.

`ml.benchmark` scores a model on the fixed validation buckets, a seeded
1,000-clip holdout from the training distribution (with train-style vs. eval
CTC loss), an SNR sweep and the recordings in `sample/`. Add `--rust-bin
target/release/code-smore` to include the pure-Rust CLI and the legacy
decoder, `--json OUT.json` / `--markdown OUT.md` to save the results, and
`--fast` for a smoke test in under 10 seconds. The results for the shipped
model are in [`docs/model-benchmarks.md`](../docs/model-benchmarks.md).

## Docker (CUDA, Blackwell sm_120)

Build from the **repository root** (`.dockerignore` excludes `.venv/`, `runs/`,
`.git/`, `.mj/`, `target/`, build artifacts so the context stays small):

```sh
docker build -f ml/Dockerfile -t code-smore-ml:latest .
```

Run on `mrfusion-docker-nvidia` (NVIDIA RTX PRO 6000 Blackwell, driver 620 /
CUDA 13.5) via the CDI device:

```sh
docker run --device nvidia.com/gpu=all -it --rm -v "$PWD":/app code-smore-ml:latest \
    python -m ml.train --out /app/ml/runs/train --device cuda
# (`--gpus all` works too if the NVIDIA runtime is configured.)
```

The image is `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime` — cu128 carries the
Blackwell `sm_120` kernels that older cu124 / PyTorch 2.6 images lack.
