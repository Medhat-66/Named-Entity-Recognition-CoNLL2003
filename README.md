# 🏷️ Named Entity Recognition — CoNLL-2003

A complete, production-quality Named Entity Recognition (NER) system built
from scratch: four model architectures, a professional training pipeline,
seqeval-based evaluation, rich visualizations, and an interactive Gradio
deployment.

## Overview

This project detects and classifies named entities in text into four
categories using the classic **CoNLL-2003** benchmark dataset:

| Tag | Meaning |
|-----|---------|
| PER | Person |
| ORG | Organization |
| LOC | Location |
| MISC | Miscellaneous entity |

Four architectures are implemented, trained, and compared head-to-head:

1. **LSTM** — unidirectional LSTM + character-CNN baseline
2. **BiLSTM** — bidirectional LSTM + character-CNN
3. **BiLSTM + CRF** — BiLSTM encoder with a from-scratch linear-chain CRF decoder
4. **DistilBERT** (fine-tuned) — pretrained Transformer via HuggingFace `transformers`

## Features

- End-to-end pipeline: data loading → preprocessing → training → evaluation → deployment
- Modular, typed, documented, PEP8-compliant Python code
- Custom CRF layer implemented from scratch (forward algorithm + Viterbi decoding)
- Character-level CNN features for robust unknown-word handling (RNN models)
- Subword tokenization with correct token–label alignment (Transformer model)
- Professional training loop: mixed precision, gradient clipping, LR scheduling, early stopping, checkpointing
- Entity-level evaluation with `seqeval` (precision / recall / F1 per entity type)
- Training curves, F1 curves, and model-comparison bar charts
- Colored entity highlighting (HTML) for qualitative inspection
- Interactive Gradio web app for live inference

## Dataset

[CoNLL-2003](https://huggingface.co/datasets/conll2003), loaded directly via
the HuggingFace `datasets` library. It contains English news-wire text with
IOB2-tagged entities across train / validation / test splits (14,041 / 3,250
/ 3,453 sentences).

## Model Architectures

| Model | Encoder | Decoder | Notes |
|-------|---------|---------|-------|
| LSTM | Word emb. + char-CNN + 2-layer LSTM | Linear + softmax | Left-context only |
| BiLSTM | Word emb. + char-CNN + 2-layer BiLSTM | Linear + softmax | Full-sentence context |
| BiLSTM-CRF | Same BiLSTM encoder | Linear-chain CRF (Viterbi) | Enforces valid tag transitions |
| DistilBERT | Pretrained Transformer | Token-classification head | Best accuracy, pretrained knowledge |

See `evaluation/comparison.py` for a detailed discussion of *why* each
architecture outperforms the previous one.

## Project Structure

```
Named_Entity_Recognition/
├── data/                  # Dataset loading, vocab, preprocessing
├── notebooks/              # Exploratory data analysis notebook
├── models/                 # LSTM, BiLSTM, CRF, BiLSTM-CRF, Transformer
├── training/                # Trainers, early stopping
├── evaluation/               # seqeval metrics, visualization, comparison
├── deployment/                # (Gradio app also runnable via app.py)
├── utils/                      # Global config, seeding
├── outputs/                     # Checkpoints, figures, logs, results
├── app.py                        # Gradio web application
├── train.py                       # Main training orchestration script
├── inference.py                    # Inference helpers for both model families
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Installation

```bash
git clone <your-repo-url>
cd Named_Entity_Recognition
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Training

Train all four models with default settings:

```bash
python train.py
```

Train a subset, or override epochs / batch size:

```bash
python train.py --models bilstm bilstm_crf distilbert
python train.py --epochs 10 --batch_size 16
```

Training automatically uses GPU + mixed precision when available, applies
early stopping (patience=3 on validation F1), clips gradients, saves the
best checkpoint per model, and writes loss/F1 curves to `outputs/figures/`.

## Evaluation

Metrics are computed with `seqeval` at the entity level (not token level),
matching the standard CoNLL-2003 evaluation protocol:

- Precision, Recall, F1 for PER, ORG, LOC, MISC
- Overall (micro-averaged) Precision / Recall / F1
- Full classification report

Results are saved to `outputs/results_summary.json` and
`outputs/model_comparison.csv`.

## Results

Actual results from a training run (LSTM/BiLSTM: 2-3 epochs, DistilBERT: 2 epochs, CPU):

| Model | Precision | Recall | F1-score |
|-------|-----------|--------|----------|
| LSTM | 0.5442 | 0.6195 | 0.5794 |
| BiLSTM | 0.7417 | 0.7764 | 0.7587 |
| BiLSTM-CRF | 0.7924 | 0.8001 | 0.7962 |
| DistilBERT | 0.8861 | 0.8987 | 0.8924 |

Per-entity F1 (DistilBERT): PER 0.959, ORG 0.860, LOC 0.912, MISC 0.770.

Results improve monotonically across the architecture progression
(LSTM → BiLSTM → BiLSTM-CRF → DistilBERT), consistent with the
theoretical expectations discussed in `evaluation/comparison.py`.
Longer training (more epochs) would further improve all four models.

## Deployment

Launch the interactive Gradio demo (uses the best-performing fine-tuned
DistilBERT checkpoint if present, otherwise falls back to the base
pretrained model):

```bash
python app.py
```

The app lets users type free text, then displays each detected entity
highlighted in a type-specific color along with its predicted label and
confidence score.

## Future Work

- Add BiLSTM-CRF with pretrained GloVe/FastText embeddings
- Support additional languages via multilingual CoNLL corpora
- Add ONNX export and quantization for faster CPU inference
- Active-learning loop for annotating new domain-specific entities
- Ensemble the Transformer and BiLSTM-CRF predictions

## License

Released under the [MIT License](LICENSE).
