from typing import List, Optional
import torch
import torch.nn as nn
from models.bilstm_model import BiLSTMTagger
from models.crf import CRF

class BiLSTMCRFTagger(nn.Module):

    def __init__(self, word_vocab_size: int, char_vocab_size: int, num_labels: int, word_emb_dim: int=100, hidden_dim: int=256, num_layers: int=2, dropout: float=0.3) -> None:
        super().__init__()
        self.encoder = BiLSTMTagger(word_vocab_size, char_vocab_size, num_labels, word_emb_dim, hidden_dim, num_layers, dropout)
        self.crf = CRF(num_labels)

    def _get_emissions(self, input_ids: torch.Tensor, char_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder.get_encoder_output(input_ids, char_ids, attention_mask)
        return self.encoder.classifier(hidden)

    def forward(self, input_ids: torch.Tensor, char_ids: torch.Tensor, attention_mask: torch.Tensor, labels: Optional[torch.Tensor]=None):
        emissions = self._get_emissions(input_ids, char_ids, attention_mask)
        if labels is not None:
            safe_labels = labels.clone()
            safe_labels[safe_labels == -100] = 0
            loss = self.crf(emissions, safe_labels, attention_mask)
            return loss
        else:
            return self.crf.decode(emissions, attention_mask)
