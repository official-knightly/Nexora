"""Deterministic character-based byte-pair-style subword tokenizer."""
from collections import Counter

class Tokenizer:
    def __init__(self, vocab, merges=()):
        self.vocab = list(vocab)
        self.merges = [tuple(pair) for pair in merges]
        self.ids = {s:i for i,s in enumerate(self.vocab)}

    @classmethod
    def train(cls, text, vocab_size=256):
        if not text or vocab_size < 1:
            raise ValueError("Need text and positive vocabulary size")
        vocab = sorted(set(text))
        if vocab_size < len(vocab):
            raise ValueError("Vocabulary size smaller than character alphabet")
        pieces = list(text)
        merges = []
        while len(vocab) < vocab_size:
            counts = Counter(zip(pieces, pieces[1:]))
            candidates = [(n, pair) for pair,n in counts.items()
                          if n >= 2 and pair[0]+pair[1] not in vocab]
            if not candidates:
                break
            _, pair = max(candidates)
            merged = pair[0]+pair[1]
            pieces = cls._merge(pieces, pair)
            merges.append(pair)
            vocab.append(merged)
        return cls(vocab, merges)

    @staticmethod
    def _merge(pieces, pair):
        out, i = [], 0
        while i < len(pieces):
            if i+1 < len(pieces) and (pieces[i], pieces[i+1]) == pair:
                out.append(pair[0]+pair[1])
                i += 2
            else:
                out.append(pieces[i])
                i += 1
        return out

    def encode(self, text):
        pieces = list(text)
        if any(c not in self.ids for c in pieces):
            raise ValueError("Text contains characters absent from training vocabulary")
        for pair in self.merges:
            pieces = self._merge(pieces, pair)
        return [self.ids[p] for p in pieces]

    def decode(self, tokens):
        return ''.join(self.vocab[t] for t in tokens)
