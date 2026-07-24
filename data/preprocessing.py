from typing import Dict, List, Tuple
import torch
from torch.utils.data import DataLoader, Dataset
from data.vocabulary import CharVocabulary, Vocabulary
from utils.config import CONFIG

class RNNNerDataset(Dataset):

    def __init__(self, sentences: List[List[str]], tag_ids: List[List[int]], word_vocab: Vocabulary, char_vocab: CharVocabulary, max_seq_len: int=CONFIG.max_seq_length, max_word_len: int=20) -> None:
        self.sentences = sentences
        self.tag_ids = tag_ids
        self.word_vocab = word_vocab
        self.char_vocab = char_vocab
        self.max_seq_len = max_seq_len
        self.max_word_len = max_word_len

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        tokens = self.sentences[index][:self.max_seq_len]
        labels = self.tag_ids[index][:self.max_seq_len]
        word_ids = self.word_vocab.encode(tokens)
        char_ids = [self.char_vocab.encode_word(w, self.max_word_len) for w in tokens]
        seq_len = len(word_ids)
        pad_len = self.max_seq_len - seq_len
        attention_mask = [1] * seq_len + [0] * pad_len
        word_ids = word_ids + [0] * pad_len
        labels = labels + [-100] * pad_len
        char_ids = char_ids + [[0] * self.max_word_len] * pad_len
        return {'input_ids': torch.tensor(word_ids, dtype=torch.long), 'char_ids': torch.tensor(char_ids, dtype=torch.long), 'attention_mask': torch.tensor(attention_mask, dtype=torch.long), 'labels': torch.tensor(labels, dtype=torch.long)}

def build_rnn_dataloaders(train_sentences, train_tags, val_sentences, val_tags, test_sentences, test_tags, batch_size: int=CONFIG.batch_size) -> Tuple[DataLoader, DataLoader, DataLoader, Vocabulary, CharVocabulary]:
    word_vocab = Vocabulary(min_freq=CONFIG.min_word_freq)
    word_vocab.build(train_sentences)
    char_vocab = CharVocabulary()
    char_vocab.build(train_sentences)
    train_ds = RNNNerDataset(train_sentences, train_tags, word_vocab, char_vocab)
    val_ds = RNNNerDataset(val_sentences, val_tags, word_vocab, char_vocab)
    test_ds = RNNNerDataset(test_sentences, test_tags, word_vocab, char_vocab)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return (train_loader, val_loader, test_loader, word_vocab, char_vocab)

def align_labels_with_tokens(labels: List[int], word_ids: List[int]) -> List[int]:
    aligned = []
    previous_word_id = None
    for word_id in word_ids:
        if word_id is None:
            aligned.append(-100)
        elif word_id != previous_word_id:
            aligned.append(labels[word_id])
        else:
            aligned.append(-100)
        previous_word_id = word_id
    return aligned

def tokenize_and_align_labels(examples: Dict, tokenizer, max_length: int=CONFIG.max_seq_length) -> Dict:
    tokenized_inputs = tokenizer(examples['tokens'], truncation=True, is_split_into_words=True, max_length=max_length, padding='max_length')
    all_labels = []
    for i, labels in enumerate(examples['ner_tags']):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        aligned = align_labels_with_tokens(labels, word_ids)
        all_labels.append(aligned)
    tokenized_inputs['labels'] = all_labels
    return tokenized_inputs

def build_transformer_dataloaders(dataset, tokenizer, batch_size: int=CONFIG.batch_size):
    tokenized = dataset.map(lambda ex: tokenize_and_align_labels(ex, tokenizer), batched=True, remove_columns=dataset['train'].column_names)
    tokenized.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
    train_loader = DataLoader(tokenized['train'], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(tokenized['validation'], batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(tokenized['test'], batch_size=batch_size, shuffle=False)
    return (train_loader, val_loader, test_loader)
