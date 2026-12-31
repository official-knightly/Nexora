"""LoRA and weight-only quantization for the dense Nexora transformer."""
import json
import math
from pathlib import Path

from .core.dense import Tensor, cross_entropy
from .models.transformer import Nexora


def quantize(source, destination, bits=8):
    """Write symmetric per-tensor integer weights (JSON representation)."""
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    if data.get("version") not in (4, 5):
        raise ValueError("Expected a supported float checkpoint")
    weights = data.pop("weights")
    limit = (1 << (bits - 1)) - 1
    scale = max((abs(float(value)) for value in weights), default=0.0) / limit or 1.0
    data["quantization"] = {
        "bits": bits,
        "scale": scale,
        "values": [max(-limit, min(limit, round(float(value) / scale))) for value in weights],
    }
    Path(destination).write_text(json.dumps(data), encoding="utf-8")


def load_quantized(path):
    """Load quantized values into the dense float CPU backend."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    quantization = data.pop("quantization")
    bits, scale = quantization.get("bits"), quantization.get("scale")
    if bits not in (4, 8) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid quantization metadata")
    limit = (1 << (bits - 1)) - 1
    values = quantization.get("values")
    if not isinstance(values, list) or any(type(value) is not int or abs(value) > limit for value in values):
        raise ValueError("Invalid quantized values")
    weights = [value * scale for value in values]
    if data.get("version") != 4:
        raise ValueError("Incompatible quantized checkpoint")
    model = Nexora(data["chars"], data["hidden"], data["context"], data["heads"], data["layers"],
                   architecture="legacy" if data["version"] == 4 else data["architecture"])
    model.tokenizer = model.tokenizer.__class__(data["chars"], data["merges"])
    model._set_weights(weights)
    return model


class OutputLoRA:
    """Train a low-rank delta on Nexora's output projection only."""
    def __init__(self, model, rank=2, alpha=4.0, seed=42):
        import random
        if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Invalid LoRA rank or alpha")
        self.model, self.rank, self.alpha = model, rank, float(alpha)
        rng = random.Random(seed)
        self.a = Tensor([[rng.uniform(-0.01, 0.01) for _ in range(rank)]
                         for _ in range(model.hidden)], requires_grad=True)
        self.b = Tensor([[0.0 for _ in model.chars] for _ in range(rank)], requires_grad=True)
        self.base = model.output
        self.merged = False

    def _logits(self, tokens):
        tokens = list(tokens)[-self.model.context:]
        if not tokens:
            raise ValueError("Adapter forward needs at least one token")
        features = self.model.forward_features_batch(tokens, 1, len(tokens))
        final = features.row(len(tokens) - 1).reshape(1, self.model.hidden)
        delta = (self.a @ self.b) * (self.alpha / self.rank)
        return (final @ (self.base + delta)).row(0)

    def forward(self, tokens):
        return self._logits(tokens)

    def train(self, text, epochs=1, lr=0.01):
        if epochs < 1 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("Invalid adapter training settings")
        tokens = self.model.tokenizer.encode(text)
        if len(tokens) < 2:
            raise ValueError("Need at least two tokens")
        for epoch in range(epochs):
            loss_total = 0.0
            for index in range(1, len(tokens)):
                context = tokens[max(0, index - self.model.context):index]
                self.model.zero_grad()
                self.a.zero_grad()
                self.b.zero_grad()
                logits = self._logits(context).reshape(1, len(self.model.chars))
                loss = cross_entropy(logits, [tokens[index]])
                loss.backward()
                loss_total += loss.item()
                for parameter in (self.a, self.b):
                    for j, grad in enumerate(parameter.grad):
                        parameter.data[j] -= lr * max(-1.0, min(1.0, grad))
            print(f"adapter epoch {epoch + 1}: loss {loss_total / (len(tokens) - 1):.4f}")

    def save(self, path):
        payload = {
            "format": "nexora-output-lora-v1",
            "rank": self.rank,
            "alpha": self.alpha,
            "hidden": self.model.hidden,
            "vocab": self.model.chars,
            "a": [self.a.data[i * self.rank:(i + 1) * self.rank]
                  for i in range(self.model.hidden)],
            "b": [self.b.data[i * len(self.model.chars):(i + 1) * len(self.model.chars)]
                  for i in range(self.rank)],
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, model, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (data.get("format") != "nexora-output-lora-v1"
                or data.get("hidden") != model.hidden
                or data.get("vocab") != model.chars):
            raise ValueError("Incompatible adapter")
        obj = cls(model, data["rank"], data["alpha"])
        for tensor, rows in ((obj.a, data.get("a")), (obj.b, data.get("b"))):
            if not isinstance(rows, list) or len(rows) != tensor.shape[0]:
                raise ValueError("Invalid adapter shape")
            width = tensor.shape[1]
            if any(not isinstance(row, list) or len(row) != width for row in rows):
                raise ValueError("Invalid adapter shape")
            values = [value for row in rows for value in row]
            if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
                raise ValueError("Invalid adapter weights")
            tensor.data[:] = [float(value) for value in values]
        return obj

    def merge(self):
        """Merge the low-rank update into the base output matrix once."""
        if self.merged:
            raise ValueError("Adapter has already been merged")
        delta = self.a @ self.b
        scale = self.alpha / self.rank
        for index, value in enumerate(delta.data):
            self.base.data[index] += scale * value
        self.merged = True
        return self.model
