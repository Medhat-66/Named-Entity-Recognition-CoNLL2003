from typing import Dict, List
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

def compute_seqeval_metrics(true_labels: List[List[str]], pred_labels: List[List[str]]) -> Dict:
    overall_precision = precision_score(true_labels, pred_labels, mode=None, scheme=IOB2)
    overall_recall = recall_score(true_labels, pred_labels, mode=None, scheme=IOB2)
    overall_f1 = f1_score(true_labels, pred_labels, mode=None, scheme=IOB2)
    report = classification_report(true_labels, pred_labels, output_dict=True, scheme=IOB2)
    per_entity = {}
    for entity_type in ['PER', 'ORG', 'LOC', 'MISC']:
        if entity_type in report:
            per_entity[entity_type] = {'precision': report[entity_type]['precision'], 'recall': report[entity_type]['recall'], 'f1': report[entity_type]['f1-score'], 'support': report[entity_type]['support']}
    return {'overall_precision': overall_precision, 'overall_recall': overall_recall, 'overall_f1': overall_f1, 'per_entity': per_entity, 'full_report': report}

def print_metrics_report(metrics: Dict, model_name: str='Model') -> None:
    print('=' * 60)
    print(f'Evaluation Report: {model_name}')
    print('=' * 60)
    print(f"Overall Precision : {metrics['overall_precision']:.4f}")
    print(f"Overall Recall    : {metrics['overall_recall']:.4f}")
    print(f"Overall F1-score  : {metrics['overall_f1']:.4f}")
    print('\nPer-entity performance:')
    header_entity = 'Entity'
    header_precision = 'Precision'
    header_recall = 'Recall'
    header_f1 = 'F1'
    header_support = 'Support'
    print(f'{header_entity:8s} {header_precision:>10s} {header_recall:>10s} {header_f1:>10s} {header_support:>10s}')
    for entity, vals in metrics['per_entity'].items():
        print(f"{entity:8s} {vals['precision']:>10.4f} {vals['recall']:>10.4f} {vals['f1']:>10.4f} {vals['support']:>10}")
    print('=' * 60)
