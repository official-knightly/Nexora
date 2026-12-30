"""Nexora: a small, from-scratch character neural language model."""
import argparse
import json
import math
import random
from pathlib import Path


class Nexora:
    """One-hot input -> tanh hidden layer -> softmax next-character prediction."""
    def __init__(self, chars, hidden=32, seed=42):
        self.chars = chars
        self.ids = {c: i for i, c in enumerate(chars)}
        self.hidden = hidden
        self.rng = random.Random(seed)
        n = len(chars)
        self.emb = [[self.rng.uniform(-0.1, 0.1) for _ in range(hidden)] for _ in chars]
        self.out = [[self.rng.uniform(-0.1, 0.1) for _ in range(n)] for _ in range(hidden)]
        self.bias = [0.0] * n

    def forward(self, token):
        h = [math.tanh(x) for x in self.emb[token]]
        logits = [self.bias[j] + sum(h[k] * self.out[k][j] for k in range(self.hidden))
                  for j in range(len(self.chars))]
        peak = max(logits)
        exps = [math.exp(x - peak) for x in logits]
        total = sum(exps)
        return h, [x / total for x in exps]

    def train(self, text, epochs=5, lr=0.05):
        if len(text) < 2:
            raise ValueError("Training text needs at least two characters.")
        if any(c not in self.ids for c in text):
            raise ValueError("Text contains characters outside the model vocabulary.")
        tokens = [self.ids[c] for c in text]
        for epoch in range(epochs):
            loss = 0.0
            for a, b in zip(tokens, tokens[1:]):
                h, p = self.forward(a)
                loss -= math.log(max(p[b], 1e-30))
                d = p[:]
                d[b] -= 1.0
                dh = [sum(self.out[k][j] * d[j] for j in range(len(d))) * (1-h[k]**2)
                      for k in range(self.hidden)]
                for k in range(self.hidden):
                    for j in range(len(d)):
                        self.out[k][j] -= lr * h[k] * d[j]
                    self.emb[a][k] -= lr * dh[k]
                for j in range(len(d)):
                    self.bias[j] -= lr * d[j]
            print(f"epoch {epoch+1}: loss {loss/(len(tokens)-1):.4f}")

    def generate(self, prompt, length=100, temperature=1.0):
        if temperature <= 0 or length < 0:
            raise ValueError("Temperature must be positive and length nonnegative.")
        if not prompt or prompt[-1] not in self.ids:
            raise ValueError("Prompt must end with a character in the vocabulary.")
        result = prompt
        token = self.ids[prompt[-1]]
        for _ in range(length):
            _, p = self.forward(token)
            logs = [math.log(max(x, 1e-300)) / temperature for x in p]
            peak = max(logs)
            token = self.rng.choices(range(len(p)), weights=[math.exp(x-peak) for x in logs])[0]
            result += self.chars[token]
        return result

    def save(self, path):
        Path(path).write_text(json.dumps(dict(chars=self.chars, hidden=self.hidden,
            emb=self.emb, out=self.out, bias=self.bias)), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(data["chars"], data["hidden"])
        model.emb, model.out, model.bias = data["emb"], data["out"], data["bias"]
        return model


def main():
    parser = argparse.ArgumentParser(description="Nexora scratch neural brain")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("text", help="UTF-8 training text file")
    train.add_argument("--checkpoint", default="nexora.json")
    train.add_argument("--epochs", type=int, default=5)
    train.add_argument("--hidden", type=int, default=32)
    train.add_argument("--lr", type=float, default=0.05)
    gen = sub.add_parser("generate")
    gen.add_argument("prompt")
    gen.add_argument("--checkpoint", default="nexora.json")
    gen.add_argument("--length", type=int, default=100)
    gen.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()
    try:
        if args.command == "train":
            if args.epochs < 1 or args.hidden < 1 or args.lr <= 0:
                raise ValueError("epochs, hidden and learning rate must be positive")
            text = Path(args.text).read_text(encoding="utf-8")
            if len(text) < 2:
                raise ValueError("Training text needs at least two characters.")
            model = Nexora(sorted(set(text)), args.hidden)
            model.train(text, args.epochs, args.lr)
            model.save(args.checkpoint)
            print("Saved", args.checkpoint)
        else:
            model = Nexora.load(args.checkpoint)
            print(model.generate(args.prompt, args.length, args.temperature))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
