"""Dependency-free sampling strategies for Nexora token generation.

All filtering and probability calculations use the Python standard library.
"""
import math


def sample_token(logits, rng, temperature=1.0, top_k=None, top_p=1.0,
                repetition_penalty=1.0, recent_tokens=()):
    """Sample one token using temperature, top-k, nucleus and repetition penalty."""
    values = [float(value) for value in logits]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("Logits must be a non-empty sequence of finite values")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and greater than zero")
    if top_k is not None and (type(top_k) is not int or top_k < 0):
        raise ValueError("top_k must be a non-negative integer or None")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be finite and greater than zero")

    seen = set()
    for token in recent_tokens:
        if type(token) is not int or not 0 <= token < len(values):
            raise ValueError("recent_tokens contains an invalid token id")
        seen.add(token)
    if repetition_penalty != 1.0:
        for token in seen:
            values[token] = (values[token] / repetition_penalty
                             if values[token] > 0
                             else values[token] * repetition_penalty)

    scaled = [value / temperature for value in values]
    order = sorted(range(len(scaled)), key=scaled.__getitem__, reverse=True)
    if top_k:
        order = order[:min(top_k, len(order))]
    peak = scaled[order[0]]
    weights = {index: math.exp(scaled[index] - peak) for index in order}
    total = sum(weights.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Could not construct a valid sampling distribution")
    probabilities = [(index, weights[index] / total) for index in order]

    if top_p < 1.0:
        kept = []
        cumulative = 0.0
        for item in probabilities:
            kept.append(item)
            cumulative += item[1]
            if cumulative >= top_p:
                break
        probabilities = kept

    total = sum(probability for _, probability in probabilities)
    threshold = rng.random() * total
    cumulative = 0.0
    for token, probability in probabilities:
        cumulative += probability
        if threshold < cumulative:
            return token
    return probabilities[-1][0]
