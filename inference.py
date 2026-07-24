from typing import Dict, List, Tuple
import torch
from data.vocabulary import CharVocabulary, Vocabulary
from utils.config import CONFIG

def simple_tokenize(text: str) -> List[str]:
    import re
    tokens = re.findall('\\w+|[^\\w\\s]', text)
    return tokens

@torch.no_grad()
def predict_entities_transformer(text: str, model, tokenizer, device: torch.device) -> List[Tuple[str, str, float]]:
    tokens = simple_tokenize(text)
    if not tokens:
        return []
    encoding = tokenizer(tokens, is_split_into_words=True, return_tensors='pt', truncation=True, max_length=CONFIG.max_seq_length)
    encoding = {k: v.to(device) for k, v in encoding.items()}
    model.eval()
    outputs = model(**encoding)
    probs = torch.softmax(outputs.logits, dim=-1)[0]
    pred_ids = probs.argmax(dim=-1).tolist()
    confidences = probs.max(dim=-1).values.tolist()
    word_ids = tokenizer(tokens, is_split_into_words=True).word_ids()
    results = []
    seen_words = set()
    for idx, word_id in enumerate(word_ids):
        if word_id is None or word_id in seen_words:
            continue
        seen_words.add(word_id)
        label = CONFIG.id2label[pred_ids[idx]]
        results.append((tokens[word_id], label, confidences[idx]))
    return results

@torch.no_grad()
def predict_entities_rnn(text: str, model, word_vocab: Vocabulary, char_vocab: CharVocabulary, device: torch.device, use_crf: bool=False) -> List[Tuple[str, str, float]]:
    tokens = simple_tokenize(text)
    if not tokens:
        return []
    word_ids = torch.tensor([word_vocab.encode(tokens)], dtype=torch.long).to(device)
    char_ids = torch.tensor([[char_vocab.encode_word(t) for t in tokens]], dtype=torch.long).to(device)
    attention_mask = torch.ones_like(word_ids).to(device)
    model.eval()
    if use_crf:
        predictions = model(word_ids, char_ids, attention_mask)[0]
        confidences = [1.0] * len(predictions)
    else:
        logits = model(word_ids, char_ids, attention_mask)
        probs = torch.softmax(logits, dim=-1)[0]
        predictions = probs.argmax(dim=-1).tolist()
        confidences = probs.max(dim=-1).values.tolist()
    results = [(tok, CONFIG.id2label[pred], conf) for tok, pred, conf in zip(tokens, predictions, confidences)]
    return results

def group_entities(token_label_pairs: List[Tuple[str, str, float]]) -> List[Dict]:
    entities = []
    current_tokens, current_type, current_confs = ([], None, [])
    for token, label, conf in token_label_pairs:
        if label == 'O':
            if current_tokens:
                entities.append({'text': ' '.join(current_tokens), 'type': current_type, 'confidence': round(sum(current_confs) / len(current_confs), 3)})
                current_tokens, current_type, current_confs = ([], None, [])
            continue
        prefix, entity_type = label.split('-')
        if prefix == 'B' or entity_type != current_type:
            if current_tokens:
                entities.append({'text': ' '.join(current_tokens), 'type': current_type, 'confidence': round(sum(current_confs) / len(current_confs), 3)})
            current_tokens, current_type, current_confs = ([token], entity_type, [conf])
        else:
            current_tokens.append(token)
            current_confs.append(conf)
    if current_tokens:
        entities.append({'text': ' '.join(current_tokens), 'type': current_type, 'confidence': round(sum(current_confs) / len(current_confs), 3)})
    return entities
