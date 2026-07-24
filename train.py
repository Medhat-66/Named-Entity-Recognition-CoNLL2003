import argparse
import json
import os
import torch
from data.data_loader import get_splits, load_conll2003, print_dataset_summary
from data.preprocessing import build_rnn_dataloaders, build_transformer_dataloaders
from evaluation.comparison import build_comparison_table, measure_model_memory
from evaluation.metrics import print_metrics_report
from evaluation.visualization import plot_f1_curve, plot_loss_curves, plot_model_comparison
from models.bilstm_crf_model import BiLSTMCRFTagger
from models.bilstm_model import BiLSTMTagger
from models.lstm_model import LSTMTagger
from models.transformer_model import build_transformer_model, build_transformer_tokenizer
from training.rnn_trainer import RNNTrainer
from training.transformer_trainer import TransformerTrainer
from utils.config import CONFIG, set_seed

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train NER models on CoNLL-2003')
    parser.add_argument('--models', nargs='+', default=['lstm', 'bilstm', 'bilstm_crf', 'distilbert'], choices=['lstm', 'bilstm', 'bilstm_crf', 'distilbert'], help='Which models to train.')
    parser.add_argument('--epochs', type=int, default=CONFIG.num_epochs)
    parser.add_argument('--batch_size', type=int, default=CONFIG.batch_size)
    parser.add_argument('--seed', type=int, default=CONFIG.seed)
    return parser.parse_args()

def sentences_and_tags(split):
    sentences = [ex['tokens'] for ex in split]
    tags = [ex['ner_tags'] for ex in split]
    return (sentences, tags)

def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    dataset = load_conll2003()
    print_dataset_summary(dataset)
    train_split, val_split, test_split = get_splits(dataset)
    train_sents, train_tags = sentences_and_tags(train_split)
    val_sents, val_tags = sentences_and_tags(val_split)
    test_sents, test_tags = sentences_and_tags(test_split)
    results = {}
    histories = {}
    if any((m in args.models for m in ['lstm', 'bilstm', 'bilstm_crf'])):
        train_loader, val_loader, test_loader, word_vocab, char_vocab = build_rnn_dataloaders(train_sents, train_tags, val_sents, val_tags, test_sents, test_tags, batch_size=args.batch_size)
        print(f'Word vocab size: {len(word_vocab)} | Char vocab size: {len(char_vocab)}')
        rnn_configs = {'LSTM': (LSTMTagger, 'lstm', False), 'BiLSTM': (BiLSTMTagger, 'bilstm', False), 'BiLSTM-CRF': (BiLSTMCRFTagger, 'bilstm_crf', True)}
        for display_name, (model_cls, key, use_crf) in rnn_configs.items():
            if key not in args.models:
                continue
            sep = '#' * 60
            print(f'\n{sep}\nTraining {display_name}\n{sep}')
            model = model_cls(word_vocab_size=len(word_vocab), char_vocab_size=len(char_vocab), num_labels=CONFIG.num_labels, hidden_dim=CONFIG.rnn_hidden_dim, num_layers=CONFIG.rnn_num_layers, dropout=CONFIG.rnn_dropout)
            trainer = RNNTrainer(model, display_name, device, use_crf=use_crf)
            ckpt_path = os.path.join(CONFIG.checkpoint_dir, f'{key}_best.pt')
            history = trainer.fit(train_loader, val_loader, num_epochs=args.epochs, checkpoint_path=ckpt_path)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            test_metrics = trainer.evaluate(test_loader)
            test_metrics['training_time_seconds'] = history['training_time_seconds']
            test_metrics['inference_speed'] = len(test_sents) / max(history['training_time_seconds'], 1e-06)
            test_metrics['memory_mb'] = measure_model_memory(model)
            print_metrics_report(test_metrics, display_name)
            results[display_name] = test_metrics
            histories[display_name] = history
            plot_loss_curves(history, display_name)
            plot_f1_curve(history, display_name)
    if 'distilbert' in args.models:
        sep = '#' * 60
        print(f'\n{sep}\nTraining DistilBERT\n{sep}')
        tokenizer = build_transformer_tokenizer()
        model = build_transformer_model(CONFIG.num_labels)
        train_loader, val_loader, test_loader = build_transformer_dataloaders(dataset, tokenizer, batch_size=args.batch_size)
        num_training_steps = len(train_loader) * args.epochs
        trainer = TransformerTrainer(model, device, num_training_steps)
        ckpt_dir = os.path.join(CONFIG.checkpoint_dir, 'distilbert_best')
        history = trainer.fit(train_loader, val_loader, num_epochs=args.epochs, checkpoint_dir=ckpt_dir)
        from transformers import AutoModelForTokenClassification
        best_model = AutoModelForTokenClassification.from_pretrained(ckpt_dir).to(device)
        trainer.model = best_model
        test_metrics = trainer.evaluate(test_loader)
        test_metrics['training_time_seconds'] = history['training_time_seconds']
        test_metrics['inference_speed'] = len(test_sents) / max(history['training_time_seconds'], 1e-06)
        test_metrics['memory_mb'] = measure_model_memory(best_model)
        print_metrics_report(test_metrics, 'DistilBERT')
        results['DistilBERT'] = test_metrics
        histories['DistilBERT'] = history
        plot_loss_curves(history, 'DistilBERT')
        plot_f1_curve(history, 'DistilBERT')
    if len(results) > 1:
        comparison_df = build_comparison_table(results)
        print('\nModel Comparison Table:')
        print(comparison_df.to_string(index=False))
        comparison_df.to_csv(os.path.join(CONFIG.output_dir, 'model_comparison.csv'), index=False)
        plot_model_comparison(results)
    summary = {name: {'overall_precision': r['overall_precision'], 'overall_recall': r['overall_recall'], 'overall_f1': r['overall_f1'], 'per_entity': r['per_entity'], 'training_time_seconds': r['training_time_seconds'], 'memory_mb': r['memory_mb']} for name, r in results.items()}
    with open(os.path.join(CONFIG.output_dir, 'results_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print('\nAll requested models trained. Results saved to outputs/results_summary.json')
if __name__ == '__main__':
    main()
