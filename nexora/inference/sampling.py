"""Dependency-free next-token sampling for Nexora."""
import math


def sample_token(logits, rng, temperature=1.0, top_k=0, top_p=1.0,
                 repetition_penalty=1.0, recent=()):
    """Sample a token index. Temperature zero selects the highest adjusted logit."""
    if (not math.isfinite(temperature) or temperature < 0
            or type(top_k) is not int or top_k < 0
            or not math.isfinite(top_p) or not 0 < top_p <= 1
            or not math.isfinite(repetition_penalty) or repetition_penalty < 1):
        raise ValueError("Invalid sampling settings")
    scores = list(logits)
    if not scores or not all(math.isfinite(x) for x in scores):
        raise ValueError("Logits must be nonempty and finite")
    for token in set(recent):
        if type(token) is not int or not 0 <= token < len(scores):
            raise ValueError("Invalid recent token")
        scores[token] = (scores[token] / repetition_penalty if scores[token] > 0
                         else scores[token] * repetition_penalty)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    if temperature == 0:
        return order[0]
    if top_k:
        order = order[:top_k]
    peak = scores[order[0]]
    weights = [math.exp((scores[i] - peak) / temperature) for i in order]
    if top_p < 1:
        cutoff = top_p * sum(weights)
        total = 0.0
        for n, weight in enumerate(weights, 1):
            total += weight
            if total >= cutoff:
                order, weights = order[:n], weights[:n]
                break
    return rng.choices(order, weights=weights, k=1)[0]
