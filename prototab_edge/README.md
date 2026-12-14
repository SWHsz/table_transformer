# ProtoTab-Edge

ProtoTab-Edge classifies a bidirectional network flow from an ordered table of
packet fields. Each packet becomes one token. Four temporal Transformer blocks
learn how the packets in the flow relate to each other. The default model
uses the first 20 packets and trains from scratch.

## Quick start

Run these commands from the repository root with Python 3.10 or newer.
The Edge package has its own dependencies in `pyproject.toml`.

```bash
python -m pip install -e .
python -m unittest discover -s tests -p 'test_edge_*.py' -v
```

The tests use synthetic data. The following example runs a forward pass on
two flows of different lengths without any data files.

```python
import torch
from prototab_edge import ProtoTabEdge

model = ProtoTabEdge(num_classes=41, window=20).eval()
x = torch.randn(2, 20, 22)
attn_mask = torch.zeros(2, 1, 1, 20)
attn_mask[1, ..., 8:] = -10000.0  # Only the first eight packets exist.

with torch.inference_mode():
    logits = model(x, attn_mask)
assert logits.shape == (2, 41)
print(sum(p.numel() for p in model.parameters()), model.macs())
```

## Architecture

| Stage | Operation | Output |
| --- | --- | --- |
| Field embedding | Independent affine map per scalar field plus field and packet offsets | `[B, T, 22, 128]` |
| Field projection | Shared linear 128 → 32 and GELU | `[B, T, 22, 32]` |
| Packet projection | Concatenate in field order, linear 704 → 192, LayerNorm, GELU | `[B, T, 192]` |
| Temporal encoder | Four pre-norm blocks with six 32-dimensional heads and FFN width 576 | `[B, T, 192]` |
| Flow representation | Mean over real packets using the additive attention mask | `[B, 192]` |
| Classifier | LayerNorm, linear 192 → 256, GELU, dropout, linear 256 → C | `[B, C]` |

This is the **K=0 + 4T** configuration. Each field occupies a separate
32-dimensional slice before the packet projection. Self-attention operates
only along the packet axis. Call `model.features(x, attn_mask)` for the
192-dimensional flow representation.

For 41 classes and 20 packets the state dict contains **1,755,314 parameters**.
It preserves both classifier heads for strict compatibility with the research
checkpoints. Only `heads[1]` runs, leaving **1,694,985 active parameters**.
The constructor reproduces the original initialization order for seeded runs.
The forward pass uses **34,727,168 MACs per flow** (0.06945 GFLOPs at two FLOPs
per MAC). This count includes the active classifier and omits normalization,
activations and reductions.

## Train and evaluate

Start with preprocessed `flows_X.npy` of shape `[N, S, 56]` and integer
`flows_y.npy` of shape `[N]`. Use [the field and split specification](DATA.md)
to check column order, units and missing values. Training data and trained
weights are not bundled. The loader reads the requested prefix, selects
22 fields, binarizes positive `tcp.segment` references and computes the mask
from the packet marker before projection. It rejects a window longer than S.

```bash
python -m prototab_edge.train \
  --features data/flows_X.npy --labels data/flows_y.npy \
  --fold 0 --out runs/fold0
```

- Use `--fold all` for stratified three-fold evaluation. Each fold gets its own
  train, validation and test indices. Validation uses 10% of the non-test rows.
  The summary reports the unweighted fold mean and sample standard deviation.
- Use `--split path/to/split.npz` for a predefined partition. This option
  replaces `--fold`. Use it for grouped splits, where the same visit or session
  must stay in a single partition.
- The default seed is 999. The training recipe uses 80 epochs, batches of 64,
  AdamW with peak learning rate 0.0003 and weight decay 0.01, four warmup
  epochs starting at 20% of the peak, cosine annealing to 0.00001, label
  smoothing 0.05, dropout 0.1 and gradient norm clipping at 1.
- The CLI uses CUDA with BF16 autocast when supported and FP32 otherwise.
  Use `--device cpu` or `--precision fp32` to select a specific path. For
  direct comparisons match hardware, precision and evaluation batch size.
  `--preload` caches the compact tensors on the selected device. The default
  streams batches from memory-mapped arrays.
- Each run needs a fresh output directory. The earliest checkpoint with the
  highest validation macro-F1 is evaluated on the test set once. Scores are
  fractions in `[0, 1]`. Macro-F1 includes every class and assigns zero to
  a class with no true or predicted instances.

| File | Contents |
| --- | --- |
| `split.npz` | Original row IDs in `train`, `val` and `test` order |
| `history.jsonl` | Per-epoch loss, learning rate and validation metrics |
| `best.pt` | PyTorch state dict for the selected epoch |
| `result.json` | Model size, split counts, selected epoch and test metrics |
| `test.npz` | Held-out row IDs `ids`, true labels `y` and predictions `pred` |
| `summary.json` | Aggregate metrics for `--fold all` |

To evaluate an existing checkpoint, provide its matching split and the same
class mapping, packet window and source row order used during training.

```bash
python -m prototab_edge.train \
  --features data/flows_X.npy --labels data/flows_y.npy \
  --split runs/fold0/split.npz --checkpoint runs/fold0/best.pt \
  --out runs/evaluation
```

## Export fixed-shape graphs

Install only the optional backends you need. These commands assume a 41-class
checkpoint trained with a 20-packet window. Change `--num-classes` and
`--window` to match your checkpoint. Use a new output path for each batch size.

```bash
python -m pip install -e '.[onnx]'
python -m prototab_edge.export --checkpoint runs/fold0/best.pt \
  --num-classes 41 --window 20 --batch-size 1 --output runs/edge.onnx

python -m pip install -e '.[coreml]'
python -m prototab_edge.export --checkpoint runs/fold0/best.pt \
  --num-classes 41 --window 20 --batch-size 1 --output runs/edge.mlpackage
```

Both graphs consume `x` and `attn_mask` and return `logits`. Prepare the
22 fields and floating-point mask outside the model. Mask values must be
`0.0` for real packets and `-10000.0` for padding.

| Target | Compute setting | Input and output types |
| --- | --- | --- |
| ONNX opset 17 | FP16 by default, use `--precision fp32` for FP32 | Same as compute setting |
| Core ML ML Program, iOS 18 | FP16 | FP32 |

The exporter checks strict weight loading, finite PyTorch probe logits,
fixed shapes, rank at most four and absence of graph control flow. It prints
a JSON summary. Run the test command again after installing optional packages
to enable graph export and ONNX Runtime tests. Core ML execution and device
placement require a separate test on Apple hardware.

Tested with Python 3.11, PyTorch 2.9.1, NumPy 2.3.5, scikit-learn 1.7.2,
ONNX 1.18.0, ONNX Runtime 1.22.0 and coremltools 9.0.
