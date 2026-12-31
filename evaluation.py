"""Evaluate a Nexora checkpoint on held-out text."""
import argparse
import math
from pathlib import Path

from nexora.models.transformer import Nexora


def evaluate(model, text):
    tokens = model.tokenizer.encode(text)
    if len(tokens) < 2:
        raise ValueError("Evaluation needs at least two tokens")
    loss = 0.0
    correct = 0
    for index in range(1, len(tokens)):
        logits = model.forward(tokens[max(0, index - model.context):index]).data
        peak = max(logits)
        log_partition = peak + math.log(sum(math.exp(value - peak) for value in logits))
        loss += log_partition - logits[tokens[index]]
        correct += max(range(len(logits)), key=logits.__getitem__) == tokens[index]
    count = len(tokens) - 1
    mean_loss = loss / count
    return {
        "tokens": count,
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss) if mean_loss < 709 else float("inf"),
        "accuracy": correct / count,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("text")
    args = parser.parse_args()
    try:
        model = Nexora.load(args.checkpoint)
        print(evaluate(model, Path(args.text).read_text(encoding="utf-8")))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
