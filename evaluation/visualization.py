import os
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from utils.config import CONFIG
ENTITY_COLORS = {'PER': '#FF6B6B', 'ORG': '#4ECDC4', 'LOC': '#FFD93D', 'MISC': '#A78BFA'}

def plot_loss_curves(history: Dict, model_name: str, save_dir: str=CONFIG.figures_dir) -> str:
    plt.figure(figsize=(8, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    plt.plot(epochs, history['train_loss'], marker='o', label='Train Loss')
    plt.plot(epochs, history['val_loss'], marker='s', label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{model_name} — Training / Validation Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    path = os.path.join(save_dir, f"{model_name.lower().replace(' ', '_')}_loss_curve.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path

def plot_f1_curve(history: Dict, model_name: str, save_dir: str=CONFIG.figures_dir) -> str:
    plt.figure(figsize=(8, 5))
    epochs = range(1, len(history['val_f1']) + 1)
    plt.plot(epochs, history['val_f1'], marker='o', color='green', label='Validation F1')
    plt.xlabel('Epoch')
    plt.ylabel('F1-score')
    plt.title(f'{model_name} — Validation F1 per Epoch')
    plt.legend()
    plt.grid(alpha=0.3)
    path = os.path.join(save_dir, f"{model_name.lower().replace(' ', '_')}_f1_curve.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path

def plot_model_comparison(results: Dict[str, Dict], save_dir: str=CONFIG.figures_dir) -> str:
    model_names = list(results.keys())
    precisions = [results[m]['overall_precision'] for m in model_names]
    recalls = [results[m]['overall_recall'] for m in model_names]
    f1s = [results[m]['overall_f1'] for m in model_names]
    x = range(len(model_names))
    width = 0.25
    plt.figure(figsize=(10, 6))
    plt.bar([i - width for i in x], precisions, width=width, label='Precision')
    plt.bar(list(x), recalls, width=width, label='Recall')
    plt.bar([i + width for i in x], f1s, width=width, label='F1-score')
    plt.xticks(list(x), model_names, rotation=15)
    plt.ylabel('Score')
    plt.title('Model Comparison: Precision / Recall / F1')
    plt.legend()
    plt.grid(alpha=0.3, axis='y')
    path = os.path.join(save_dir, 'model_comparison.png')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path

def tokens_labels_to_html(tokens: List[str], labels: List[str]) -> str:
    html_parts = []
    i = 0
    while i < len(tokens):
        label = labels[i]
        if label == 'O':
            html_parts.append(tokens[i])
            i += 1
            continue
        entity_type = label.split('-')[-1]
        color = ENTITY_COLORS.get(entity_type, '#CCCCCC')
        entity_tokens = [tokens[i]]
        i += 1
        while i < len(tokens) and labels[i] == f'I-{entity_type}':
            entity_tokens.append(tokens[i])
            i += 1
        joined_tokens = ' '.join(entity_tokens)
        span = f'<span style="background-color:{color}; padding:2px 4px; border-radius:4px; margin:0 2px;">{joined_tokens} <sub style="font-weight:bold;">{entity_type}</sub></span>'
        html_parts.append(span)
    return ' '.join(html_parts)
