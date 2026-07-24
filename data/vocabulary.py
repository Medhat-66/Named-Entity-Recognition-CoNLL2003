from collections import Counter
from typing import Dict, List

class Vocabulary:

    def __init__(self, pad_token: str='<PAD>', unk_token: str='<UNK>', min_freq: int=1) -> None:
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.min_freq = min_freq
        self.word2idx: Dict[str, int] = {pad_token: 0, unk_token: 1}
        self.idx2word: Dict[int, str] = {0: pad_token, 1: unk_token}

    def build(self, sentences: List[List[str]]) -> None:
        counter = Counter()
        for sent in sentences:
            counter.update((w.lower() for w in sent))
        idx = len(self.word2idx)
        for word, freq in counter.items():
            if freq >= self.min_freq and word not in self.word2idx:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1

    def encode(self, tokens: List[str]) -> List[int]:
        return [self.word2idx.get(t.lower(), self.word2idx[self.unk_token]) for t in tokens]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.idx2word.get(i, self.unk_token) for i in ids]

    def __len__(self) -> int:
        return len(self.word2idx)

class CharVocabulary:

    def __init__(self, pad_token: str='<PAD>', unk_token: str='<UNK>') -> None:
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.char2idx: Dict[str, int] = {pad_token: 0, unk_token: 1}
        self.idx2char: Dict[int, str] = {0: pad_token, 1: unk_token}

    def build(self, sentences: List[List[str]]) -> None:
        chars = set()
        for sent in sentences:
            for word in sent:
                chars.update(list(word))
        idx = len(self.char2idx)
        for c in sorted(chars):
            if c not in self.char2idx:
                self.char2idx[c] = idx
                self.idx2char[idx] = c
                idx += 1

    def encode_word(self, word: str, max_len: int=20) -> List[int]:
        ids = [self.char2idx.get(c, self.char2idx[self.unk_token]) for c in word]
        if len(ids) < max_len:
            ids = ids + [self.char2idx[self.pad_token]] * (max_len - len(ids))
        else:
            ids = ids[:max_len]
        return ids

    def __len__(self) -> int:
        return len(self.char2idx)
