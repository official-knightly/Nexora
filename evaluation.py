"""Evaluate a Nexora checkpoint on held-out text."""
import argparse
import math
from pathlib import Path
from nexora.models.transformer import Nexora
from nexora.core.tensor import softmax

def evaluate(model, text):
    tokens = model.tokenizer.encode(text)
    if len(tokens) < 2:
        raise ValueError("Evaluation needs at least two tokens")
    loss = 0.
    correct = 0
    for i in range(1,len(tokens)):
        logits = model.forward(tokens[max(0,i-model.context):i])
        loss -= softmax(logits)[tokens[i]].log().x
        correct += max(range(len(logits)),key=lambda j:logits[j].x)==tokens[i]
    n = len(tokens)-1
    mean = loss/n
    return dict(tokens=n,loss=mean,perplexity=math.exp(mean) if mean<709 else float("inf"),accuracy=correct/n)

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("text")
    a=p.parse_args()
    try:
        print(evaluate(Nexora.load(a.checkpoint),Path(a.text).read_text(encoding="utf-8")))
    except (ValueError,OSError) as exc:
        p.error(str(exc))
