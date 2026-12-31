def dropout(x, p, rng, training=True):
    if not 0 <= p < 1:
        raise ValueError('p must be in [0, 1)')
    if not training or p == 0:
        return list(x)
    return [v * (0 if rng.random() < p else 1/(1-p)) for v in x]
