from typing import List, Optional
import torch
import torch.nn as nn

class CRF(nn.Module):

    def __init__(self, num_labels: int) -> None:
        super().__init__()
        self.num_labels = num_labels
        self.transitions = nn.Parameter(torch.randn(num_labels, num_labels) * 0.1)
        self.start_transitions = nn.Parameter(torch.randn(num_labels) * 0.1)
        self.end_transitions = nn.Parameter(torch.randn(num_labels) * 0.1)

    def forward(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.bool()
        gold_score = self._score_sentence(emissions, tags, mask)
        partition = self._forward_algorithm(emissions, mask)
        nll = partition - gold_score
        return nll.mean()

    def _score_sentence(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = emissions.shape
        score = self.start_transitions[tags[:, 0]] + emissions[torch.arange(batch_size), 0, tags[:, 0]]
        for i in range(1, seq_len):
            emit_score = emissions[torch.arange(batch_size), i, tags[:, i]]
            trans_score = self.transitions[tags[:, i - 1], tags[:, i]]
            score = score + (emit_score + trans_score) * mask[:, i]
        seq_lengths = mask.sum(dim=1) - 1
        last_tags = tags[torch.arange(batch_size), seq_lengths]
        score = score + self.end_transitions[last_tags]
        return score

    def _forward_algorithm(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, num_labels = emissions.shape
        alpha = self.start_transitions.unsqueeze(0) + emissions[:, 0]
        for i in range(1, seq_len):
            emit_score = emissions[:, i].unsqueeze(1)
            trans_score = self.transitions.unsqueeze(0)
            broadcast_alpha = alpha.unsqueeze(2)
            next_alpha = torch.logsumexp(broadcast_alpha + trans_score + emit_score, dim=1)
            mask_i = mask[:, i].unsqueeze(1)
            alpha = next_alpha * mask_i + alpha * ~mask_i
        alpha = alpha + self.end_transitions.unsqueeze(0)
        return torch.logsumexp(alpha, dim=1)

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> List[List[int]]:
        mask = mask.bool()
        batch_size, seq_len, num_labels = emissions.shape
        history = []
        score = self.start_transitions.unsqueeze(0) + emissions[:, 0]
        for i in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)
            trans_score = self.transitions.unsqueeze(0)
            emit_score = emissions[:, i].unsqueeze(1)
            next_score = broadcast_score + trans_score + emit_score
            best_score, best_label = next_score.max(dim=1)
            mask_i = mask[:, i].unsqueeze(1)
            score = best_score * mask_i + score * ~mask_i
            history.append(best_label)
        score = score + self.end_transitions.unsqueeze(0)
        seq_lengths = mask.sum(dim=1)
        best_paths = []
        for b in range(batch_size):
            length = seq_lengths[b].item()
            _, best_last_tag = score[b].max(dim=0)
            best_path = [best_last_tag.item()]
            for hist in reversed(history[:length - 1]):
                best_last_tag = hist[b][best_path[-1]]
                best_path.append(best_last_tag.item())
            best_path.reverse()
            best_paths.append(best_path)
        return best_paths
