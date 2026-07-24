import torch
import torch.nn as nn

class CharCNN(nn.Module):

    def __init__(self, char_vocab_size: int, char_emb_dim: int=30, num_filters: int=30, kernel_size: int=3) -> None:
        super().__init__()
        self.char_embedding = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_emb_dim, num_filters, kernel_size, padding=kernel_size // 2)
        self.output_dim = num_filters

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len, max_word_len = char_ids.shape
        char_ids = char_ids.view(batch * seq_len, max_word_len)
        embedded = self.char_embedding(char_ids)
        embedded = embedded.transpose(1, 2)
        conv_out = torch.relu(self.conv(embedded))
        pooled = torch.max(conv_out, dim=2)[0]
        return pooled.view(batch, seq_len, -1)

class LSTMTagger(nn.Module):

    def __init__(self, word_vocab_size: int, char_vocab_size: int, num_labels: int, word_emb_dim: int=100, hidden_dim: int=256, num_layers: int=2, dropout: float=0.3) -> None:
        super().__init__()
        self.word_embedding = nn.Embedding(word_vocab_size, word_emb_dim, padding_idx=0)
        self.char_cnn = CharCNN(char_vocab_size)
        lstm_input_dim = word_emb_dim + self.char_cnn.output_dim
        self.lstm = nn.LSTM(lstm_input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0, bidirectional=False)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, input_ids: torch.Tensor, char_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        word_embeds = self.word_embedding(input_ids)
        char_feats = self.char_cnn(char_ids)
        combined = torch.cat([word_embeds, char_feats], dim=-1)
        lengths = attention_mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(combined, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=input_ids.size(1))
        lstm_out = self.dropout(lstm_out)
        logits = self.classifier(lstm_out)
        return logits
