import os
import random
from dataclasses import dataclass, field
from typing import List
import numpy as np

@dataclass
class Config:
    seed: int = 42
    dataset_name: str = 'conll2003'
    dataset_revision: str = 'refs/convert/parquet'
    label_names: List[str] = field(default_factory=lambda: ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC', 'B-MISC', 'I-MISC'])
    data_dir: str = 'data'
    output_dir: str = 'outputs'
    checkpoint_dir: str = 'outputs/checkpoints'
    figures_dir: str = 'outputs/figures'
    logs_dir: str = 'outputs/logs'
    max_seq_length: int = 128
    min_word_freq: int = 1
    embedding_dim: int = 100
    unk_token: str = '<UNK>'
    pad_token: str = '<PAD>'
    rnn_hidden_dim: int = 256
    rnn_num_layers: int = 2
    rnn_dropout: float = 0.3
    transformer_model_name: str = 'distilbert-base-uncased'
    batch_size: int = 32
    num_epochs: int = 15
    learning_rate_rnn: float = 0.001
    learning_rate_transformer: float = 5e-05
    weight_decay: float = 1e-05
    grad_clip_norm: float = 5.0
    early_stopping_patience: int = 3
    warmup_ratio: float = 0.1

    def __post_init__(self) -> None:
        for path in [self.data_dir, self.output_dir, self.checkpoint_dir, self.figures_dir, self.logs_dir]:
            os.makedirs(path, exist_ok=True)

    @property
    def num_labels(self) -> int:
        return len(self.label_names)

    @property
    def id2label(self) -> dict:
        return {i: l for i, l in enumerate(self.label_names)}

    @property
    def label2id(self) -> dict:
        return {l: i for i, l in enumerate(self.label_names)}

def set_seed(seed: int=42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
CONFIG = Config()
