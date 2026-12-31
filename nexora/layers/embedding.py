def embed(tokens, token_weights, position_weights):
    return [[a+b for a,b in zip(token_weights[t], position_weights[i])] for i,t in enumerate(tokens)]
