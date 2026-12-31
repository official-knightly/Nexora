"""Small, deterministic token dataset utilities for Nexora training."""
import random


class TokenDataset:
    """A contiguous token stream that yields independent next-token windows."""

    def __init__(self, tokens, sequence_length):
        tokens = tuple(tokens)
        if type(sequence_length) is not int or sequence_length < 1:
            raise ValueError("sequence_length must be a positive integer")
        if len(tokens) < sequence_length + 1:
            raise ValueError("Dataset needs at least sequence_length + 1 tokens")
        if any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError("Tokens must be nonnegative integers")
        self.tokens = tokens
        self.sequence_length = sequence_length
        self.window_count = len(tokens) - sequence_length

    def sample_batch(self, batch_size=1, rng=None):
        """Sample random windows and return flattened inputs and next-token targets."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        rng = rng if rng is not None else random
        inputs, targets = [], []
        for _ in range(batch_size):
            start = rng.randrange(self.window_count)
            end = start + self.sequence_length
            inputs.extend(self.tokens[start:end])
            targets.extend(self.tokens[start + 1:end + 1])
        return inputs, targets


def split_tokens(tokens, validation_fraction=0.1):
    """Split a token stream in order; validation is the final contiguous segment."""
    tokens = tuple(tokens)
    if (not 0.0 < validation_fraction < 1.0
            or len(tokens) < 4):
        raise ValueError("Need at least four tokens and a validation fraction between 0 and 1")
    split_at = int(len(tokens) * (1.0 - validation_fraction))
    if split_at < 2 or len(tokens) - split_at < 2:
        raise ValueError("Train and validation splits must each contain at least two tokens")
    return tokens[:split_at], tokens[split_at:]
