"""LoRA and weight-only quantization for the dense Nexora transformer."""
import json
import math
import hashlib
import random
from contextlib import contextmanager
from pathlib import Path

from .core.dense import Tensor, cross_entropy
from .models.transformer import Nexora


def quantize(source, destination, bits=8):
    """Write symmetric per-tensor integer weights (JSON representation)."""
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    if data.get("version") not in (4, 5, 6):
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
    version = data.get("version")
    if version not in (4, 5, 6):
        raise ValueError("Incompatible quantized checkpoint")
    model = Nexora(
        data["chars"], data["hidden"], data["context"], data["heads"], data["layers"],
        architecture="legacy" if version == 4 else data.get("architecture", "modern"),
        kv_heads=data.get("kv_heads", data["heads"]),
    )
    model.tokenizer = model.tokenizer.__class__(data["chars"], data["merges"])
    model._set_weights(weights)
    model._quantization_bits = bits
    model._quantization_scale = scale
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


class FullModelLoRA:
    """Frozen-base LoRA adapters for every transformer linear projection.

    The base model is never updated. Each projection receives a trainable
    low-rank A@B update; normalization and embeddings remain frozen.
    """
    format_name = "nexora-full-lora-v1"

    def __init__(self, model, rank=2, alpha=4.0, seed=42):
        if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Invalid LoRA rank or alpha")
        self.model, self.rank, self.alpha = model, rank, float(alpha)
        rng = random.Random(seed)
        self.deltas = {}
        for name, weight in model.named_linear_weights().items():
            in_features, out_features = weight.shape
            a = Tensor([[rng.uniform(-0.02, 0.02) for _ in range(rank)]
                        for _ in range(in_features)], requires_grad=True)
            b = Tensor([[0.0 for _ in range(out_features)]
                        for _ in range(rank)], requires_grad=True)
            self.deltas[name] = (a, b)
        self.quantization_bits = getattr(model, "_quantization_bits", None)
        self.merged = False

    @property
    def parameters(self):
        return [tensor for pair in self.deltas.values() for tensor in pair]

    def zero_grad(self):
        for tensor in self.parameters:
            tensor.zero_grad()

    def _base_signature(self):
        description = {
            "architecture": self.model.architecture,
            "hidden": self.model.hidden,
            "context": self.model.context,
            "heads": self.model.heads,
            "kv_heads": self.model.kv_heads,
            "layers": self.model.layers,
            "chars": self.model.chars,
            "weights": self.model.weights,
        }
        encoded = json.dumps(description, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @contextmanager
    def activate(self):
        if self.merged:
            raise RuntimeError("This adapter has already been merged")
        previous = self.model._active_lora
        self.model._active_lora = self
        try:
            yield self.model
        finally:
            self.model._active_lora = previous

    def generate(self, prompt, length=100, temperature=1.0):
        with self.activate():
            return self.model.generate(prompt, length, temperature)

    def train(self, text, epochs=1, lr=0.01, batch_size=1,
              accumulation_steps=1, grad_clip=1.0):
        if (len(text) < 2 or type(epochs) is not int or epochs < 1
                or type(batch_size) is not int or batch_size < 1
                or type(accumulation_steps) is not int or accumulation_steps < 1
                or not math.isfinite(lr) or lr <= 0
                or not math.isfinite(grad_clip) or grad_clip <= 0):
            raise ValueError("Invalid adapter training settings")
        tokens = self.model.tokenizer.encode(text)
        if len(tokens) < 2:
            raise ValueError("Need at least two tokens")
        sequence_length = min(self.model.context, len(tokens) - 1)
        steps_per_epoch = max(1, math.ceil((len(tokens) - 1) /
                                           (batch_size * sequence_length)))
        first = [[0.0] * len(t.data) for t in self.parameters]
        second = [[0.0] * len(t.data) for t in self.parameters]
        step = 0
        original_flags = [tensor.requires_grad for tensor in self.model._weight_tensors]
        old_adapter = self.model._active_lora
        for tensor in self.model._weight_tensors:
            tensor.requires_grad = False
        self.model._active_lora = self
        try:
            for epoch in range(epochs):
                total_loss = 0.0
                accumulated = 0
                for micro in range(steps_per_epoch):
                    if accumulated == 0:
                        self.zero_grad()
                    inputs, targets = [], []
                    max_start = max(0, len(tokens) - sequence_length - 1)
                    for _ in range(batch_size):
                        start = self.model.rng.randint(0, max_start)
                        inputs.extend(tokens[start:start + sequence_length])
                        targets.extend(tokens[start + 1:start + sequence_length + 1])
                    loss = cross_entropy(
                        self.model.forward_batch(inputs, batch_size, sequence_length), targets
                    )
                    loss.backward()
                    total_loss += loss.item()
                    accumulated += 1
                    if accumulated == accumulation_steps or micro + 1 == steps_per_epoch:
                        norm_sq = 0.0
                        for parameter in self.parameters:
                            for i, grad in enumerate(parameter.grad):
                                parameter.grad[i] = grad / accumulated
                                norm_sq += parameter.grad[i] ** 2
                        clip = min(1.0, grad_clip / (math.sqrt(norm_sq) + 1e-12))
                        step += 1
                        for p_index, parameter in enumerate(self.parameters):
                            for i, gradient in enumerate(parameter.grad):
                                grad = gradient * clip
                                m = first[p_index][i] = 0.9 * first[p_index][i] + 0.1 * grad
                                v = second[p_index][i] = 0.999 * second[p_index][i] + 0.001 * grad * grad
                                m_hat = m / (1.0 - 0.9 ** step)
                                v_hat = v / (1.0 - 0.999 ** step)
                                parameter.data[i] -= lr * m_hat / (math.sqrt(v_hat) + 1e-8)
                        accumulated = 0
                print("LoRA epoch {}: loss {:.4f}".format(epoch + 1, total_loss / steps_per_epoch))
        finally:
            for tensor, flag in zip(self.model._weight_tensors, original_flags):
                tensor.requires_grad = flag
            self.model._active_lora = old_adapter

    def save(self, path):
        payload = {
            "format": self.format_name,
            "rank": self.rank,
            "alpha": self.alpha,
            "base_signature": self._base_signature(),
            "quantization_bits": self.quantization_bits,
            "deltas": {
                name: {
                    "a": [a.data[i * self.rank:(i + 1) * self.rank]
                          for i in range(a.shape[0])],
                    "b": [b.data[i * b.shape[1]:(i + 1) * b.shape[1]]
                          for i in range(b.shape[0])],
                }
                for name, (a, b) in self.deltas.items()
            },
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, model, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != cls.format_name:
            raise ValueError("Not a compatible Nexora LoRA adapter")
        adapter = cls(model, data["rank"], data["alpha"])
        if data.get("base_signature") != adapter._base_signature():
            raise ValueError("Adapter base checkpoint does not match this model")
        if data.get("quantization_bits") != adapter.quantization_bits:
            raise ValueError("Adapter quantization mode does not match the base model")
        rows = data.get("deltas")
        if not isinstance(rows, dict) or set(rows) != set(adapter.deltas):
            raise ValueError("Adapter projection names do not match the model")
        for name, (a, b) in adapter.deltas.items():
            saved = rows[name]
            for tensor, key in ((a, "a"), (b, "b")):
                matrix = saved.get(key)
                if not isinstance(matrix, list) or len(matrix) != tensor.shape[0]:
                    raise ValueError("Invalid adapter tensor shape")
                if any(not isinstance(row, list) or len(row) != tensor.shape[1] for row in matrix):
                    raise ValueError("Invalid adapter tensor shape")
                values = [value for row in matrix for value in row]
                if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
                    raise ValueError("Invalid adapter values")
                tensor.data[:] = [float(value) for value in values]
        return adapter

    def merge(self):
        if self.merged:
            raise ValueError("Adapter has already been merged")
        named = self.model.named_linear_weights()
        scale = self.alpha / self.rank
        for name, (a, b) in self.deltas.items():
            delta = a @ b
            base = named[name]
            for index, value in enumerate(delta.data):
                base.data[index] += scale * value
        self.merged = True
        return self.model


class QLoRA(FullModelLoRA):
    """LoRA training on a frozen quantized-checkpoint base.

    Quantized integer values are dequantized to float for this pure-Python
    reference backend. This is not a packed NF4/int4 compute kernel.
    """
    format_name = "nexora-qlora-v1"

    def __init__(self, model, rank=2, alpha=4.0, seed=42):
        if getattr(model, "_quantization_bits", None) not in (4, 8):
            raise ValueError("QLoRA requires a model loaded from a 4-bit or 8-bit checkpoint")
        super().__init__(model, rank, alpha, seed)
