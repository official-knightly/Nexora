"""From-scratch batched causal transformer running on Nexora's dense CPU tensors."""
import json
import math
import random
from pathlib import Path

from ..core.dense import Tensor, cross_entropy
from ..data.pipeline import TokenDataset
from tokenizer import Tokenizer


def _grouped_kv_head(query_head, query_heads, kv_heads):
    """Map contiguous query-head groups onto shared key/value heads."""
    if (type(query_head) is not int or type(query_heads) is not int
            or type(kv_heads) is not int or query_heads < 1 or kv_heads < 1
            or query_heads % kv_heads or not 0 <= query_head < query_heads):
        raise ValueError("Invalid grouped-query head mapping")
    return query_head // (query_heads // kv_heads)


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
    def __init__(self, chars, hidden=8, context=8, heads=2, layers=1, seed=42,
                 architecture="modern", kv_heads=None):
        if not chars or hidden < 1 or context < 1 or heads < 1 or hidden % heads or layers < 1:
            raise ValueError("Invalid model dimensions; hidden must be divisible by heads.")
        if architecture not in ("modern", "legacy"):
            raise ValueError("Unknown architecture")
        if architecture == "modern" and (hidden // heads) % 2:
            raise ValueError("RoPE requires an even head width")
        if kv_heads is None:
            kv_heads = heads if architecture == "legacy" else max(1, heads // 2)
        if type(kv_heads) is not int or kv_heads < 1 or kv_heads > heads or heads % kv_heads:
            raise ValueError("kv_heads must be a positive divisor of query heads")
        self.architecture = architecture
        self.kv_heads = kv_heads
        self._active_lora = None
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
                matrix(hidden, (hidden // heads) * kv_heads),  # grouped key
                matrix(hidden, (hidden // heads) * kv_heads),  # grouped value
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

    def _linear(self, x, weight, name):
        result = x @ weight
        adapter = self._active_lora
        if adapter is not None and name in adapter.deltas:
            a, b = adapter.deltas[name]
            result = result + ((x @ a) @ b) * (adapter.alpha / adapter.rank)
        return result

    def named_linear_weights(self):
        """Stable names and references for every transformer projection."""
        named = {}
        for index, block in enumerate(self.blocks):
            names = ("q", "k", "v", "o", "ff_up", "ff_down")
            for name, weight in zip(names, block[:6]):
                named["blocks." + str(index) + "." + name] = weight
            if self.architecture == "modern":
                named["blocks." + str(index) + ".ff_gate"] = block[6]
        named["output"] = self.output
        return named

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
            layer_index = next(i for i, candidate in enumerate(self.blocks) if candidate is block)
            prefix = "blocks." + str(layer_index) + "."
            q = self._linear(normalized, wq, prefix + "q")
            k = self._linear(normalized, wk, prefix + "k")
            v = self._linear(normalized, wv, prefix + "v")
            if self.architecture == "modern":
                q, k = q.rope(position_ids, self.heads), k.rope(position_ids, self.kv_heads)

            head_outputs = []
            for head in range(self.heads):
                start = head * head_width
                end = start + head_width
                kv_start = _grouped_kv_head(head, self.heads, self.kv_heads) * head_width
                qh = q.slice_cols(start, end)
                kh = k.slice_cols(kv_start, kv_start + head_width)
                vh = v.slice_cols(kv_start, kv_start + head_width)
                scores = (qh @ kh.transpose()) * (1.0 / math.sqrt(head_width))
                probabilities = scores.causal_softmax(batch_size, sequence_length)
                head_outputs.append(probabilities @ vh)

            attention = self._linear(Tensor.concat_cols(head_outputs), wo, prefix + "o")
            residual = x + attention
            if self.architecture == "legacy":
                ff_norm = residual.layer_norm_rows(gain2, bias2)
                ff_up = self._linear(ff_norm, w1, prefix + "ff_up").tanh()
                feed_forward = self._linear(ff_up, w2, prefix + "ff_down")
            else:
                normed = residual.rms_norm_rows(gain2)
                up = self._linear(normed, w1, prefix + "ff_up").silu()
                gate = self._linear(normed, block[6], prefix + "ff_gate")
                feed_forward = self._linear(up * gate, w2, prefix + "ff_down")
            x = residual + feed_forward

        return x

    def forward_batch(self, input_tokens, batch_size=1, sequence_length=None):
        features = self.forward_features_batch(input_tokens, batch_size, sequence_length)
        return self._linear(features, self.output, "output")

    def forward(self, tokens):
        """Return logits for the last token of one sequence."""
        tokens = list(tokens)[-self.context:]
        if not tokens:
            raise ValueError("Forward needs at least one token.")
        logits = self.forward_batch(tokens, batch_size=1, sequence_length=len(tokens))
        return logits.row(len(tokens) - 1)

    def evaluate(self, text):
        """Measure next-token loss, perplexity and accuracy without updating weights."""
        tokens = self.tokenizer.encode(text)
        if len(tokens) < 2:
            raise ValueError("Evaluation needs at least two tokens")
        total_loss = 0.0
        correct = 0
        count = len(tokens) - 1
        for index in range(1, len(tokens)):
            logits = self.forward(tokens[max(0, index - self.context):index]).data
            peak = max(logits)
            total_loss += peak + math.log(sum(math.exp(value - peak) for value in logits)) - logits[tokens[index]]
            correct += max(range(len(logits)), key=logits.__getitem__) == tokens[index]
        mean_loss = total_loss / count
        return {
            "tokens": count,
            "loss": mean_loss,
            "perplexity": math.exp(mean_loss) if mean_loss < 709 else float("inf"),
            "accuracy": correct / count,
        }

    def train(self, text, epochs=1, lr=0.01, batch_size=1,
              accumulation_steps=1, grad_clip=1.0, schedule="cosine",
              warmup_steps=0, min_lr=0.0, validation_text=None,
              checkpoint_path=None):
        """Train with mini-batches, gradient accumulation, global-norm clipping and LR scheduling."""
        if (len(text) < 2 or type(epochs) is not int or epochs < 1
                or type(batch_size) is not int or batch_size < 1
                or type(accumulation_steps) is not int or accumulation_steps < 1
                or type(warmup_steps) is not int or warmup_steps < 0
                or not math.isfinite(lr) or lr <= 0
                or not math.isfinite(grad_clip) or grad_clip <= 0
                or not math.isfinite(min_lr) or min_lr < 0 or min_lr > lr
                or schedule not in ("cosine", "linear", "constant")):
            raise ValueError("Invalid training data or optimizer settings")
        if self._active_lora is not None:
            raise RuntimeError("Disable active LoRA before base-model training")

        tokens = self.tokenizer.encode(text)
        if len(tokens) < 2:
            raise ValueError("Need at least two tokens")
        if validation_text is not None and len(self.tokenizer.encode(validation_text)) < 2:
            raise ValueError("Validation text needs at least two tokens")
        sequence_length = min(self.context, len(tokens) - 1)
        dataset = TokenDataset(tokens, sequence_length)
        steps_per_epoch = max(1, math.ceil(dataset.window_count / batch_size))
        updates_per_epoch = math.ceil(steps_per_epoch / accumulation_steps)
        total_updates = epochs * updates_per_epoch
        first_moments = [[0.0] * len(t.data) for t in self._weight_tensors]
        second_moments = [[0.0] * len(t.data) for t in self._weight_tensors]
        update_step = 0

        def scheduled_lr(step):
            if warmup_steps and step <= warmup_steps:
                return lr * step / warmup_steps
            if schedule == "constant":
                return lr
            decay_steps = max(1, total_updates - warmup_steps)
            # Schedule the first optimizer update at the base LR and the final
            # update at min_lr. A one-update run must not get a zero LR.
            progress = 0.0 if decay_steps == 1 else (
                (step - warmup_steps - 1) / (decay_steps - 1)
            )
            progress = min(1.0, max(0.0, progress))
            if schedule == "linear":
                factor = 1.0 - progress
            else:
                factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr + (lr - min_lr) * factor

        history = []
        current_lr = lr
        for epoch in range(epochs):
            epoch_loss = 0.0
            group_count = 0
            for micro_step in range(steps_per_epoch):
                if group_count == 0:
                    self.zero_grad()
                inputs, targets = dataset.sample_batch(batch_size, self.rng)
                loss = cross_entropy(
                    self.forward_batch(inputs, batch_size, sequence_length), targets
                )
                loss.backward()
                epoch_loss += loss.item()
                group_count += 1

                if group_count == accumulation_steps or micro_step + 1 == steps_per_epoch:
                    # Average micro-batch gradients before global-norm clipping.
                    squared_norm = 0.0
                    for parameter in self._weight_tensors:
                        for index, gradient in enumerate(parameter.grad):
                            parameter.grad[index] = gradient / group_count
                            squared_norm += parameter.grad[index] ** 2
                    norm = math.sqrt(squared_norm)
                    clip_scale = min(1.0, grad_clip / (norm + 1e-12))
                    update_step += 1
                    current_lr = scheduled_lr(update_step)
                    for p_index, parameter in enumerate(self._weight_tensors):
                        for index, gradient in enumerate(parameter.grad):
                            grad = gradient * clip_scale
                            m = first_moments[p_index][index] = (
                                0.9 * first_moments[p_index][index] + 0.1 * grad
                            )
                            v = second_moments[p_index][index] = (
                                0.999 * second_moments[p_index][index] + 0.001 * grad * grad
                            )
                            m_hat = m / (1.0 - 0.9 ** update_step)
                            v_hat = v / (1.0 - 0.999 ** update_step)
                            parameter.data[index] -= current_lr * m_hat / (math.sqrt(v_hat) + 1e-8)
                    group_count = 0

            current_lr = scheduled_lr(update_step)
            metrics = {
                "epoch": epoch + 1,
                "train_loss": epoch_loss / steps_per_epoch,
                "validation": self.evaluate(validation_text) if validation_text is not None else None,
                "learning_rate": current_lr,
            }
            history.append(metrics)
            if metrics["validation"] is None:
                print(f"epoch {epoch + 1}: train_loss {metrics['train_loss']:.4f} lr {current_lr:.6g}")
            else:
                val = metrics["validation"]
                print(
                    f"epoch {epoch + 1}: train_loss {metrics['train_loss']:.4f} "
                    f"val_loss {val['loss']:.4f} val_ppl {val['perplexity']:.3f} "
                    f"val_acc {val['accuracy']:.3f} lr {current_lr:.6g}"
                )
            if checkpoint_path is not None:
                self.save(checkpoint_path)

        return history

    def new_cache(self):
        """Create an inference-only KV cache. Rebuilds on weight changes or window rollover."""
        return KVCache(self)

    def generate(self, prompt, length=100, temperature=1.0, *, top_k=0,
                 top_p=1.0, repetition_penalty=1.0, seed=None):
        """Generate text with optional sampling filters and a local random seed."""
        from nexora.inference.sampling import sample_token
        import random
        if (not prompt or type(length) is not int or length < 0
                or not math.isfinite(temperature) or temperature < 0
                or type(top_k) is not int or top_k < 0
                or not math.isfinite(top_p) or not 0 < top_p <= 1
                or not math.isfinite(repetition_penalty) or repetition_penalty < 1):
            raise ValueError("Invalid prompt or generation settings.")
        tokens = self.tokenizer.encode(prompt)
        if not tokens:
            raise ValueError("Prompt must contain at least one token.")
        rng = self.rng if seed is None else random.Random(seed)
        cache = self.new_cache() if self.architecture == "modern" else None
        if cache is not None and length:
            cache.prefill(tokens[-self.context:])
        for step in range(length):
            logits = cache.logits if cache is not None else self.forward(tokens[-self.context:])
            token = sample_token(logits.data, rng, temperature, top_k, top_p,
                                 repetition_penalty, tokens[-self.context:])
            tokens.append(token)
            if cache is not None and step + 1 < length:
                cache.append(token, check_weights=False)
        return self.tokenizer.decode(tokens)

    def save(self, path):
        payload = dict(
            version=6, architecture=self.architecture, chars=self.chars, merges=self.tokenizer.merges,
            hidden=self.hidden, context=self.context, heads=self.heads, kv_heads=self.kv_heads,
            layers=self.layers, weights=self.weights,
        )
        destination = Path(path)
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(destination)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") not in (4, 5, 6):
            raise ValueError("Incompatible checkpoint; retrain with this version.")
        version = data["version"]
        model = cls(data["chars"], data["hidden"], data["context"],
                    data["heads"], data["layers"],
                    architecture="legacy" if version == 4 else data.get("architecture", "modern"),
                    kv_heads=data.get("kv_heads", data["heads"]))
        model.tokenizer = Tokenizer(data["chars"], data["merges"])
        model._set_weights(data["weights"])
        return model


class KVCache:
    """Single-sequence inference cache for the modern architecture.

    Cache contents are invalidated when weights change. At context rollover the
    window is recomputed, matching uncached sliding-window generation exactly.
    """
    def __init__(self, model):
        if model.architecture != "modern":
            raise ValueError("KV cache requires the modern architecture")
        self.model = model
        self.tokens = []
        self.layers = [[] for _ in model.blocks]
        self.logits = None
        self._weights = None

    def prefill(self, tokens):
        tokens = list(tokens)
        if not tokens:
            raise ValueError("Cache requires at least one token")
        self.tokens = []
        self.layers = [[] for _ in self.model.blocks]
        self.logits = None
        self._weights = tuple(self.model.weights)
        for token in tokens[-self.model.context:]:
            self._step(token)
        return self.logits

    def append(self, token, *, check_weights=True):
        """Append a token; generation may skip weight checks while weights are fixed."""
        if type(token) is not int or not 0 <= token < len(self.model.chars):
            raise ValueError("Invalid token")
        if ((check_weights and self._weights != tuple(self.model.weights))
                or len(self.tokens) >= self.model.context):
            return self.prefill(self.tokens + [token])
        self._step(token)
        return self.logits

    def _step(self, token):
        m = self.model
        if type(token) is not int or not 0 <= token < len(m.chars):
            raise ValueError("Invalid token")
        pos = len(self.tokens)
        x = m.token.gather_rows([token])
        width = m.hidden // m.heads
        for i, (block, norms) in enumerate(zip(m.blocks, m.norms)):
            wq, wk, wv, wo, w1, w2, wg = block
            gain1, gain2 = norms
            prefix = "blocks." + str(i) + "."
            n = x.rms_norm_rows(gain1)
            q = m._linear(n, wq, prefix + "q").rope([pos], m.heads).data
            k = m._linear(n, wk, prefix + "k").rope([pos], m.kv_heads).data
            v = m._linear(n, wv, prefix + "v").data
            self.layers[i].append((k[:], v[:]))
            attended = []
            for h in range(m.heads):
                start = h * width
                kv_start = _grouped_kv_head(h, m.heads, m.kv_heads) * width
                scores = [sum(q[start+j] * key[kv_start+j] for j in range(width)) / math.sqrt(width)
                          for key, _ in self.layers[i]]
                peak = max(scores)
                probs = [math.exp(s - peak) for s in scores]
                total = sum(probs)
                attended.extend(sum(p * value[kv_start+j] for p, (_, value) in zip(probs, self.layers[i])) / total
                                for j in range(width))
            residual = x + m._linear(Tensor._make((1, m.hidden), attended), wo, prefix + "o")
            n = residual.rms_norm_rows(gain2)
            up = m._linear(n, w1, prefix + "ff_up").silu()
            gate = m._linear(n, wg, prefix + "ff_gate")
            x = residual + m._linear(up * gate, w2, prefix + "ff_down")
            # Detach each layer so inference does not retain a training graph.
            x = Tensor._make(x.shape, x.data)
        logits = m._linear(x, m.output, "output")
        self.logits = Tensor._make((len(m.chars),), logits.data)
        self.tokens.append(token)
