"""From-scratch batched causal transformer running on Nexora's dense CPU tensors."""
import json
import math
import random
from pathlib import Path

from ..core.dense import Tensor, cross_entropy
from tokenizer import Tokenizer


class _ParameterRef:
    """Scalar compatibility view over a dense parameter tensor."""
    def __init__(self, tensor, index):
        self.tensor, self.index = tensor, index

    @property
    def x(self):
        return self.tensor.data[self.index]

    @x.setter
    def x(self, value):
        self.tensor.data[self.index] = float(value)

    @property
    def grad(self):
        return self.tensor.grad[self.index]


class Nexora:
    """Small GPT-style transformer with packed mini-batches and causal attention.

    This is a CPU reference implementation built only from the Python standard
    library. It uses Nexora's own tensor/autodiff code, not pretrained weights.
    """
    def __init__(self, chars, hidden=8, context=8, heads=2, layers=1, seed=42, architecture="modern"):
        if not chars or hidden < 1 or context < 1 or heads < 1 or hidden % heads or layers < 1:
            raise ValueError("Invalid model dimensions; hidden must be divisible by heads.")
        if architecture not in ("modern", "legacy"):
            raise ValueError("Unknown architecture")
        if architecture == "modern" and (hidden // heads) % 2:
            raise ValueError("RoPE requires an even head width")
        self.architecture = architecture
        self.chars = list(chars)
        self.ids = {char: index for index, char in enumerate(self.chars)}
        if len(self.ids) != len(self.chars):
            raise ValueError("Vocabulary entries must be unique.")
        self.tokenizer = Tokenizer(self.chars)
        self.hidden, self.context = hidden, context
        self.heads, self.layers = heads, layers
        self.rng = random.Random(seed)
        self._weight_tensors = []

        def matrix(rows, cols):
            scale = 0.2
            tensor = Tensor([[self.rng.uniform(-scale, scale) for _ in range(cols)]
                             for _ in range(rows)], requires_grad=True)
            self._weight_tensors.append(tensor)
            return tensor

        def vector(size, fill=0.0):
            tensor = Tensor([fill] * size, requires_grad=True)
            self._weight_tensors.append(tensor)
            return tensor

        self.token = matrix(len(self.chars), hidden)
        self.position = matrix(context, hidden) if architecture == "legacy" else None
        self.blocks = []
        for _ in range(layers):
            self.blocks.append([
                matrix(hidden, hidden),       # query
                matrix(hidden, hidden),       # key
                matrix(hidden, hidden),       # value
                matrix(hidden, hidden),       # attention output
                matrix(hidden, 2 * hidden),   # feed-forward input
                matrix(2 * hidden, hidden),   # feed-forward output
            ])
            if architecture == "modern":
                self.blocks[-1].append(matrix(hidden, 2 * hidden))  # SwiGLU gate

        self.norms = []
        for _ in range(layers):
            if architecture == "legacy":
                self.norms.append((vector(hidden, 1.0), vector(hidden, 0.0),
                                   vector(hidden, 1.0), vector(hidden, 0.0)))
            else:
                self.norms.append((vector(hidden, 1.0), vector(hidden, 1.0)))
        self.output = matrix(hidden, len(self.chars))

    @property
    def params(self):
        """Legacy scalar parameter view, retained for inspection and old scripts."""
        return [_ParameterRef(tensor, index)
                for tensor in self._weight_tensors
                for index in range(len(tensor.data))]

    @property
    def weights(self):
        """Return checkpoint weights in the stable v4 serialization order."""
        return [value for tensor in self._weight_tensors for value in tensor.data]

    def _set_weights(self, values):
        values = list(values)
        if len(values) != sum(len(tensor.data) for tensor in self._weight_tensors):
            raise ValueError("Invalid checkpoint size.")
        offset = 0
        for tensor in self._weight_tensors:
            size = len(tensor.data)
            tensor.data[:] = [float(value) for value in values[offset:offset + size]]
            offset += size

    def zero_grad(self):
        for tensor in self._weight_tensors:
            tensor.zero_grad()

    def forward_features_batch(self, input_tokens, batch_size=1, sequence_length=None):
        """Return final hidden states for B packed, independent causal sequences."""
        input_tokens = list(input_tokens)
        if sequence_length is None:
            if batch_size < 1 or len(input_tokens) % batch_size:
                raise ValueError("Input token count must divide evenly across the batch.")
            sequence_length = len(input_tokens) // batch_size
        if (batch_size < 1 or sequence_length < 1
                or batch_size * sequence_length != len(input_tokens)
                or sequence_length > self.context):
            raise ValueError("Invalid batch or sequence dimensions.")
        if any(type(token) is not int or token < 0 or token >= len(self.chars)
               for token in input_tokens):
            raise ValueError("Input token is outside the vocabulary.")

        position_ids = [index % sequence_length for index in range(len(input_tokens))]
        x = self.token.gather_rows(input_tokens)
        if self.architecture == "legacy":
            x = x + self.position.gather_rows(position_ids)
        head_width = self.hidden // self.heads

        for block, norms in zip(self.blocks, self.norms):
            wq, wk, wv, wo, w1, w2 = block[:6]
            if self.architecture == "legacy":
                gain1, bias1, gain2, bias2 = norms
                normalized = x.layer_norm_rows(gain1, bias1)
            else:
                gain1, gain2 = norms
                normalized = x.rms_norm_rows(gain1)
            q, k, v = normalized @ wq, normalized @ wk, normalized @ wv
            if self.architecture == "modern":
                q, k = q.rope(position_ids, self.heads), k.rope(position_ids, self.heads)

            head_outputs = []
            for head in range(self.heads):
                start = head * head_width
                end = start + head_width
                qh, kh, vh = q.slice_cols(start, end), k.slice_cols(start, end), v.slice_cols(start, end)
                scores = (qh @ kh.transpose()) * (1.0 / math.sqrt(head_width))
                probabilities = scores.causal_softmax(batch_size, sequence_length)
                head_outputs.append(probabilities @ vh)

            attention = Tensor.concat_cols(head_outputs) @ wo
            residual = x + attention
            if self.architecture == "legacy":
                feed_forward = (residual.layer_norm_rows(gain2, bias2) @ w1).tanh() @ w2
            else:
                normed = residual.rms_norm_rows(gain2)
                feed_forward = ((normed @ w1).silu() * (normed @ block[6])) @ w2
            x = residual + feed_forward

        return x

    def forward_batch(self, input_tokens, batch_size=1, sequence_length=None):
        features = self.forward_features_batch(input_tokens, batch_size, sequence_length)
        return features @ self.output

    def forward(self, tokens):
        """Return logits for the last token of one sequence."""
        tokens = list(tokens)[-self.context:]
        if not tokens:
            raise ValueError("Forward needs at least one token.")
        logits = self.forward_batch(tokens, batch_size=1, sequence_length=len(tokens))
        return logits.row(len(tokens) - 1)

    def train(self, text, epochs=1, lr=0.01, batch_size=1):
        if (len(text) < 2 or epochs < 1 or batch_size < 1
                or not math.isfinite(lr) or lr <= 0):
            raise ValueError("Invalid training data or settings.")
        tokens = self.tokenizer.encode(text)
        if len(tokens) < 2:
            raise ValueError("Need at least two tokens.")

        sequence_length = min(self.context, len(tokens) - 1)
        batch_size = max(1, int(batch_size))
        steps_per_epoch = max(1, math.ceil((len(tokens) - 1) /
                                           (batch_size * sequence_length)))
        first_moments = [[0.0] * len(t.data) for t in self._weight_tensors]
        second_moments = [[0.0] * len(t.data) for t in self._weight_tensors]
        step = 0

        for epoch in range(epochs):
            epoch_loss = 0.0
            for _ in range(steps_per_epoch):
                inputs, targets = [], []
                max_start = max(0, len(tokens) - sequence_length - 1)
                for _sample in range(batch_size):
                    start = self.rng.randint(0, max_start)
                    inputs.extend(tokens[start:start + sequence_length])
                    targets.extend(tokens[start + 1:start + sequence_length + 1])

                self.zero_grad()
                logits = self.forward_batch(inputs, batch_size, sequence_length)
                loss = cross_entropy(logits, targets)
                loss.backward()
                epoch_loss += loss.item()
                step += 1

                for p_index, parameter in enumerate(self._weight_tensors):
                    for index, gradient in enumerate(parameter.grad):
                        grad = max(-1.0, min(1.0, gradient))
                        m = first_moments[p_index][index] = (
                            0.9 * first_moments[p_index][index] + 0.1 * grad
                        )
                        v = second_moments[p_index][index] = (
                            0.999 * second_moments[p_index][index] + 0.001 * grad * grad
                        )
                        m_hat = m / (1.0 - 0.9 ** step)
                        v_hat = v / (1.0 - 0.999 ** step)
                        parameter.data[index] -= lr * m_hat / (math.sqrt(v_hat) + 1e-8)

            print(f"epoch {epoch + 1}: loss {epoch_loss / steps_per_epoch:.4f}")

    def generate(self, prompt, length=100, temperature=1.0):
        if not prompt or not math.isfinite(temperature) or temperature <= 0 or length < 0:
            raise ValueError("Prompt must use training characters; invalid generation settings.")
        tokens = self.tokenizer.encode(prompt)
        for _ in range(length):
            logits = self.forward(tokens[-self.context:])
            peak = max(logits.data)
            probabilities = [math.exp((value - peak) / temperature) for value in logits.data]
            tokens.append(self.rng.choices(range(len(probabilities)), weights=probabilities)[0])
        return self.tokenizer.decode(tokens)

    def save(self, path):
        payload = dict(
            version=5, architecture=self.architecture, chars=self.chars, merges=self.tokenizer.merges,
            hidden=self.hidden, context=self.context, heads=self.heads,
            layers=self.layers, weights=self.weights,
        )
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") not in (4, 5):
            raise ValueError("Incompatible checkpoint; retrain with this version.")
        model = cls(data["chars"], data["hidden"], data["context"],
                    data["heads"], data["layers"],
                    architecture="legacy" if data["version"] == 4 else data["architecture"])
        model.tokenizer = Tokenizer(data["chars"], data["merges"])
        model._set_weights(data["weights"])
        return model
