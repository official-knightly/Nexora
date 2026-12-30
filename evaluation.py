"""Evaluate a Nexora checkpoint on held-out UTF-8 text."""
import argparse
import math
from pathlib import Path
from nexora import Nexora, softmax


def evaluate(model, text):
    tokens = model.tokenizer.encode(text)
    if len(tokens) < 2:
        raise ValueError("Evaluation needs at least two tokens")
    loss = 0.0
    correct = 0
    for i in range(1, len(tokens)):
        logits = model.forward(tokens[max(0, i-model.context):i])
        target = tokens[i]
        loss -= softmax(logits)[target].log().x
        correct += max(range(len(logits)), key=lambda j: logits[j].x) == target
    count = len(tokens)-1
    mean = loss/count
    return {"tokens": count, "loss": mean, "perplexity": math.exp(mean) if mean < 709 else float("inf"), "accuracy": correct/count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("text")
    args = parser.parse_args()
    try:
        model = Nexora.load(args.checkpoint)
        result = evaluate(model, Path(args.text).read_text(encoding="utf-8"))
        for key, value in result.items():
            print(f"{key}: {value}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
