import time
from typing import Dict, List
import pandas as pd
import torch

def measure_inference_speed(predict_fn, sample_batches: List, num_repeats: int=3) -> float:
    total_sentences = 0
    total_time = 0.0
    for _ in range(num_repeats):
        start = time.time()
        for batch in sample_batches:
            preds = predict_fn(batch)
            total_sentences += len(preds) if hasattr(preds, '__len__') else 1
        total_time += time.time() - start
    return total_sentences / total_time if total_time > 0 else 0.0

def measure_model_memory(model: torch.nn.Module) -> float:
    num_params = sum((p.numel() for p in model.parameters()))
    bytes_used = num_params * 4
    return bytes_used / 1024 ** 2

def build_comparison_table(results: Dict[str, Dict]) -> pd.DataFrame:
    rows = []
    for model_name, r in results.items():
        rows.append({'Model': model_name, 'Precision': round(r.get('overall_precision', 0.0), 4), 'Recall': round(r.get('overall_recall', 0.0), 4), 'F1-score': round(r.get('overall_f1', 0.0), 4), 'Training Time (s)': round(r.get('training_time_seconds', 0.0), 1), 'Inference Speed (sent/s)': round(r.get('inference_speed', 0.0), 2), 'Memory (MB)': round(r.get('memory_mb', 0.0), 2)})
    df = pd.DataFrame(rows).sort_values('F1-score', ascending=False).reset_index(drop=True)
    return df
COMPARISON_DISCUSSION = '\n## Why BiLSTM outperforms LSTM\nA unidirectional LSTM only sees left-side context when encoding each\ntoken. Named entities frequently depend on right-side context too\n(e.g. distinguishing "Washington" the person from "Washington" the\nlocation often requires the words that follow it). BiLSTM runs a\nforward and a backward LSTM and concatenates their hidden states, so\nevery token representation is informed by the whole sentence, which\ntypically yields a measurable F1 improvement over a plain LSTM.\n\n## Why CRF improves entity boundary detection\nA softmax classifier predicts each token\'s tag independently, which can\nproduce illegal or inconsistent sequences (e.g. an I-ORG immediately\nafter an O tag, or an I-PER following a B-ORG). A linear-chain CRF adds\na learned transition-score matrix between labels and decodes the whole\nsequence jointly via the Viterbi algorithm, so it can enforce that tag\nsequences are locally consistent. This generally produces cleaner\nentity boundaries and reduces fragmented or malformed entity spans.\n\n## Why Transformers outperform RNN-based models\nSelf-attention lets every token attend directly to every other token in\none layer, capturing long-range dependencies without the vanishing\ngradient issues that can affect RNNs on long sequences. Just as\nimportantly, DistilBERT starts from representations pretrained on a\nmassive unlabeled corpus, so it already encodes rich syntactic and\nsemantic knowledge before fine-tuning even begins.\n\n## Advantages and disadvantages\n| Architecture   | Advantages | Disadvantages |\n|-----------------|------------|----------------|\n| LSTM            | Simple, fast, low memory | Only left context, weaker accuracy |\n| BiLSTM          | Full sentence context, better accuracy than LSTM | Slower than LSTM |\n| BiLSTM + CRF    | Enforces valid tag sequences | Slowest RNN variant |\n| DistilBERT      | Highest accuracy, pretrained language knowledge | Largest model, highest compute cost |\n'
