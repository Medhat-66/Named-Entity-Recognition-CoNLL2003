from collections import Counter
from typing import Dict, Tuple
from datasets import DatasetDict, load_dataset
from utils.config import CONFIG

def load_conll2003() -> DatasetDict:
    candidates = [('conll2003', 'refs/convert/parquet'), ('eriktks/conll2003', 'refs/convert/parquet'), ('tner/conll2003', None)]
    last_error = None
    for name, revision in candidates:
        try:
            if revision:
                return load_dataset(name, revision=revision)
            return load_dataset(name)
        except Exception as e:
            last_error = e
            continue
    raise RuntimeError(f'Could not load CoNLL-2003 from any source: {last_error}')

def get_label_list(dataset: DatasetDict) -> list:
    features = dataset['train'].features['ner_tags'].feature
    return features.names

def dataset_statistics(dataset: DatasetDict) -> Dict[str, Dict]:
    label_names = get_label_list(dataset)
    stats = {}
    for split in dataset.keys():
        split_data = dataset[split]
        num_sentences = len(split_data)
        num_tokens = sum((len(ex['tokens']) for ex in split_data))
        tag_counter = Counter()
        for ex in split_data:
            for tag_id in ex['ner_tags']:
                tag_counter[label_names[tag_id]] += 1
        avg_len = num_tokens / num_sentences if num_sentences else 0
        stats[split] = {'num_sentences': num_sentences, 'num_tokens': num_tokens, 'avg_sentence_length': round(avg_len, 2), 'class_distribution': dict(tag_counter)}
    return stats

def print_dataset_summary(dataset: DatasetDict) -> None:
    print('=' * 60)
    print('CoNLL-2003 Dataset Summary')
    print('=' * 60)
    label_names = get_label_list(dataset)
    print(f'Label set ({len(label_names)}): {label_names}')
    stats = dataset_statistics(dataset)
    for split, s in stats.items():
        print(f'\n[{split.upper()}]')
        print(f"  Sentences        : {s['num_sentences']}")
        print(f"  Tokens           : {s['num_tokens']}")
        print(f"  Avg sentence len : {s['avg_sentence_length']}")
        print('  Class distribution:')
        for label, count in sorted(s['class_distribution'].items()):
            print(f'    {label:8s}: {count}')
    print('\nExample record:')
    example = dataset['train'][0]
    print(f"  tokens   : {example['tokens']}")
    print(f"  ner_tags : {[label_names[t] for t in example['ner_tags']]}")
    print('=' * 60)

def get_splits(dataset: DatasetDict) -> Tuple:
    return (dataset['train'], dataset['validation'], dataset['test'])
if __name__ == '__main__':
    ds = load_conll2003()
    print_dataset_summary(ds)
