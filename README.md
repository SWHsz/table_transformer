# ProtoTab-Edge

This branch includes **ProtoTab-Edge**, a packet-table classifier with a
field-preserving projection and four temporal Transformer blocks. The model
trains from scratch and supports fixed-shape ONNX and Core ML export.

**[Quick start and training](prototab_edge/README.md)** ·
[Input fields and splits](prototab_edge/DATA.md) ·
[Model](prototab_edge/model.py) ·
[Export](prototab_edge/README.md#export-fixed-shape-graphs)

```bash
git clone --branch prototab-edge https://github.com/SWHsz/table_transformer.git
cd table_transformer
python -m pip install -e .
python -m unittest discover -s tests -p 'test_edge_*.py' -v
```

The documentation below describes the original ProtoTab model on
[`main`](https://github.com/SWHsz/table_transformer/tree/main).

---

# ProtoTab: Protocol-Native Tabular Representation Learning for Encrypted Traffic Classification

![INFOCOM 2027](https://img.shields.io/badge/IEEE%20INFOCOM-2027-blue)
[![arXiv](https://img.shields.io/badge/arXiv-2603.10051-b31b1b.svg)](https://arxiv.org/abs/2603.10051)


> **Accepted to IEEE INFOCOM 2027 (IEEE International Conference on Computer Communications).**
> The preprint is publicly available on [arXiv](https://arxiv.org/abs/2603.10051).

This repository contains the implementation of **ProtoTab**, a protocol-native tabular representation learning framework for encrypted traffic classification.

**Paper:** [arXiv:2603.10051](https://arxiv.org/abs/2603.10051) | [PDF](https://arxiv.org/pdf/2603.10051)

## Overview

Rather than serializing network packets into byte sequences, ProtoTab represents each flow as a structured packet-field table that preserves protocol-defined field identities and temporal organization. It uses an admissible input-and-target schema, field-specific mappings, and attention along both the field and temporal axes to learn traffic representations without decrypting packet contents.

Under matched observer inputs and a common unlabeled pretraining corpus, the paper reports that ProtoTab outperforms four byte-based models across four benchmarks. On CipherSpectrum and TLS-120, it achieves 89.3% and 83.8% macro-F1, respectively. See the [paper](https://arxiv.org/abs/2603.10051v3) for the experimental setting and detailed results.

## Installation

```bash
git clone https://github.com/SWHsz/table_transformer.git
cd table_transformer
pip install -r requirements.txt
```

## Usage

Configure the dataset, local data paths, model settings, and training parameters in [`configs/default.yaml`](configs/default.yaml) or a custom YAML configuration.

The current data loaders expect preprocessed NumPy arrays under `<dataset_dir>/<dataset_name>/npy/`: `flows_X.npy` and `flows_y.npy` for supervised classification, and `X_mvm.npy` for masked value modeling (MVM) pretraining.

```bash
# List available command-line options
python main.py --help

# Masked value modeling pretraining
python main.py --task pretrain_v4 --config configs/default.yaml

# Supervised training from scratch (all parameters trainable)
python main.py --task train --config configs/default.yaml --unfrozen

# Fine-tune a pretrained model
python main.py --task train --config configs/default.yaml --pretrained_path /path/to/checkpoint.pt --unfrozen

# Evaluate a trained model
python main.py --task evaluate --config configs/default.yaml --model_path /path/to/checkpoint.pt
```

Omit `--unfrozen` in the classification training command to freeze the encoder and train only the classification head. The commands above illustrate the current command-line interface; they do not by themselves constitute a complete reproduction protocol for the paper.

## Repository Structure

```text
table_transformer/
├── configs/             # Experiment configuration
├── scripts/             # Utility scripts
├── src/
│   ├── data/            # Dataset and data processing
│   ├── models/          # Model architecture
│   ├── training/        # Training and pretraining
│   ├── inference/       # Embedding extraction and inference
│   ├── analysis/        # Model analysis
│   └── visualization/   # Visualization utilities
├── main.py              # Command-line entry point
└── requirements.txt    # Python dependencies
```

## Citation

If you find this work useful in your research, please cite our paper. The following BibTeX entry refers to the publicly available arXiv preprint.

```bibtex
@misc{huang2026prototab,
  title         = {ProtoTab: Protocol-Native Tabular Representation Learning for Encrypted Traffic Classification},
  author        = {Huang, Sizhe and Li, Zitong and Yang, Shujie},
  year          = {2026},
  eprint        = {2603.10051},
  archivePrefix = {arXiv},
  primaryClass  = {cs.NI},
  url           = {https://arxiv.org/abs/2603.10051}
}
```

## Contact

For questions about the paper or implementation, please use the repository's issue tracker.
