def layer_norm(x, gain, bias, eps=1e-5):
    mean = sum(x) * (1 / len(x))
    centered = [v-mean for v in x]
    variance = sum(v*v for v in centered) * (1 / len(x))
    scale = (variance + eps).rsqrt()
    return [v*scale*g+b for v,g,b in zip(centered,gain,bias)]
