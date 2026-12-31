"""Small dependency-free dense tensor engine with reverse-mode autodiff."""
import math
from itertools import product


def indices(shape):
    return product(*(range(n) for n in shape))


def flatten(value):
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Empty dimensions are not supported")
        parts = [flatten(x) for x in value]
        if any(shape != parts[0][0] for shape, _ in parts):
            raise ValueError("Ragged tensor")
        return (len(value),) + parts[0][0], [v for _, values in parts for v in values]
    return (), [float(value)]


class _ScalarRef:
    """Compatibility view for code that expects a scalar with an .x field."""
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

    def __float__(self):
        return self.x


class Tensor:
    """Contiguous row-major tensor. Gradients accumulate until zero_grad()."""
    def __init__(self, value, requires_grad=False):
        self.shape, self.data = flatten(value)
        self.requires_grad = bool(requires_grad)
        self.grad = [0.0] * len(self.data)
        self.parents = ()

    @classmethod
    def _make(cls, shape, data, parents=()):
        shape, data = tuple(shape), list(data)
        if any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("Tensor dimensions must be positive integers")
        expected = math.prod(shape) if shape else 1
        if expected != len(data):
            raise ValueError("Tensor data size does not match shape")
        obj = cls.__new__(cls)
        obj.shape, obj.data = shape, data
        obj.requires_grad = any(parent.requires_grad for parent, _ in parents)
        obj.grad = [0.0] * len(data)
        obj.parents = tuple(parents)
        return obj

    def __len__(self):
        if not self.shape:
            raise TypeError("Scalar tensor has no length")
        return self.shape[0]

    def __iter__(self):
        if len(self.shape) != 1:
            raise TypeError("Only vectors can be iterated as scalar views")
        return (_ScalarRef(self, i) for i in range(len(self.data)))

    def __getitem__(self, index):
        if len(self.shape) != 1 or type(index) is not int:
            raise TypeError("Scalar indexing is supported for vectors")
        if index < 0:
            index += self.shape[0]
        if index < 0 or index >= self.shape[0]:
            raise IndexError(index)
        return _ScalarRef(self, index)

    def item(self):
        if self.shape:
            raise ValueError("Expected scalar")
        return self.data[0]

    def zero_grad(self):
        self.grad[:] = [0.0] * len(self.data)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("Invalid reshape")
        if math.prod(shape) != len(self.data):
            raise ValueError("Invalid reshape")
        return Tensor._make(shape, self.data, ((self, lambda g: list(g)),))

    def row(self, index):
        if len(self.shape) != 2:
            raise ValueError("row() requires a matrix")
        rows, cols = self.shape
        if index < 0:
            index += rows
        if index < 0 or index >= rows:
            raise IndexError(index)
        start = index * cols
        def backward(grad):
            out = [0.0] * len(self.data)
            out[start:start + cols] = grad
            return out
        return Tensor._make((cols,), self.data[start:start + cols], ((self, backward),))

    def _binary(self, other, multiply):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        if self.shape == other.shape:
            shape = self.shape
            ai = bi = list(range(len(self.data)))
        elif self.shape == ():
            shape = other.shape
            ai, bi = [0] * len(other.data), list(range(len(other.data)))
        elif other.shape == ():
            shape = self.shape
            ai, bi = list(range(len(self.data))), [0] * len(self.data)
        elif len(self.shape) == 2 and other.shape == (self.shape[1],):
            shape = self.shape
            ai = list(range(len(self.data)))
            bi = [i % self.shape[1] for i in ai]
        elif len(other.shape) == 2 and self.shape == (other.shape[1],):
            shape = other.shape
            bi = list(range(len(other.data)))
            ai = [i % other.shape[1] for i in bi]
        else:
            raise ValueError("Shapes must match, be scalar, or broadcast a vector across matrix rows")

        data = [
            self.data[a] * other.data[b] if multiply
            else self.data[a] + other.data[b]
            for a, b in zip(ai, bi)
        ]

        def back_a(grad):
            out = [0.0] * len(self.data)
            for g, a, b in zip(grad, ai, bi):
                out[a] += g * (other.data[b] if multiply else 1.0)
            return out

        def back_b(grad):
            out = [0.0] * len(other.data)
            for g, a, b in zip(grad, ai, bi):
                out[b] += g * (self.data[a] if multiply else 1.0)
            return out

        return Tensor._make(shape, data, ((self, back_a), (other, back_b)))

    def __add__(self, other):
        return self._binary(other, False)

    __radd__ = __add__

    def __mul__(self, other):
        return self._binary(other, True)

    __rmul__ = __mul__

    def __sub__(self, other):
        return self + other * -1.0

    def __rsub__(self, other):
        return (-self) + other

    def __neg__(self):
        return self * -1.0

    def sum(self):
        return Tensor._make((), [sum(self.data)],
                            ((self, lambda g: [g[0]] * len(self.data)),))

    def mean(self):
        if not self.data:
            raise ValueError("Cannot average an empty tensor")
        return self.sum() * (1.0 / len(self.data))

    def _unary(self, fn, derivative):
        data = [fn(x) for x in self.data]
        slopes = [derivative(x, y) for x, y in zip(self.data, data)]
        return Tensor._make(self.shape, data,
                            ((self, lambda g: [a * b for a, b in zip(g, slopes)]),))

    def tanh(self):
        return self._unary(math.tanh, lambda x, y: 1.0 - y * y)

    def exp(self):
        return self._unary(math.exp, lambda x, y: y)

    def log(self):
        return self._unary(math.log, lambda x, y: 1.0 / x)

    def silu(self):
        """Swish/SiLU activation with a stable sigmoid."""
        def sigmoid(x):
            if x >= 0:
                return 1.0 / (1.0 + math.exp(-x))
            e = math.exp(x)
            return e / (1.0 + e)
        return self._unary(lambda x: x * sigmoid(x),
                           lambda x, y: sigmoid(x) + y * (1.0 - sigmoid(x)))

    def rms_norm_rows(self, gain, eps=1e-6):
        """Root mean square normalization, independently for each row."""
        if len(self.shape) != 2 or gain.shape != (self.shape[1],) or eps <= 0:
            raise ValueError("Invalid RMSNorm dimensions or epsilon")
        rows, width = self.shape
        inv = [1.0 / math.sqrt(sum(v*v for v in self.data[r*width:(r+1)*width]) / width + eps)
               for r in range(rows)]
        norm = [v * inv[i // width] for i, v in enumerate(self.data)]
        data = [v * gain.data[i % width] for i, v in enumerate(norm)]
        def back_x(g):
            out = [0.0] * len(g)
            for r in range(rows):
                start = r * width
                dy = [g[start+j] * gain.data[j] for j in range(width)]
                dot = sum(dy[j] * norm[start+j] for j in range(width)) / width
                for j in range(width):
                    out[start+j] = inv[r] * (dy[j] - norm[start+j] * dot)
            return out
        def back_gain(g):
            return [sum(g[r*width+j] * norm[r*width+j] for r in range(rows))
                    for j in range(width)]
        return Tensor._make(self.shape, data, ((self, back_x), (gain, back_gain)))

    def rope(self, positions, heads, base=10000.0):
        """Rotate adjacent pairs in each attention head; positions may repeat."""
        if len(self.shape) != 2 or heads < 1 or self.shape[1] % heads:
            raise ValueError("Invalid RoPE shape")
        rows, width = self.shape
        dim = width // heads
        positions = list(positions)
        if dim % 2 or len(positions) != rows or base <= 0 or any(p < 0 for p in positions):
            raise ValueError("RoPE requires even head width and nonnegative positions")
        angles = [(math.cos(p / (base ** (j / dim))), math.sin(p / (base ** (j / dim))))
                  for p in positions for h in range(heads) for j in range(0, dim, 2)]
        data = []
        for i, (c, s) in enumerate(angles):
            a, b = self.data[2*i:2*i+2]
            data.extend((a*c-b*s, a*s+b*c))
        def backward(g):
            out = []
            for i, (c, s) in enumerate(angles):
                a, b = g[2*i:2*i+2]
                out.extend((a*c+b*s, -a*s+b*c))
            return out
        return Tensor._make(self.shape, data, ((self, backward),))

    def transpose(self):
        if len(self.shape) != 2:
            raise ValueError("transpose() requires a matrix")
        rows, cols = self.shape
        data = [self.data[r * cols + c] for c in range(cols) for r in range(rows)]
        def backward(grad):
            return [grad[c * rows + r] for r in range(rows) for c in range(cols)]
        return Tensor._make((cols, rows), data, ((self, backward),))

    @property
    def T(self):
        return self.transpose()

    def slice_cols(self, start, end):
        if len(self.shape) != 2 or start < 0 or end > self.shape[1] or start >= end:
            raise ValueError("Invalid column slice")
        rows, cols = self.shape
        width = end - start
        data = [self.data[r * cols + c] for r in range(rows) for c in range(start, end)]
        def backward(grad):
            out = [0.0] * len(self.data)
            for r in range(rows):
                out[r * cols + start:r * cols + end] = grad[r * width:(r + 1) * width]
            return out
        return Tensor._make((rows, width), data, ((self, backward),))

    @staticmethod
    def concat_cols(tensors):
        tensors = list(tensors)
        if not tensors or any(len(t.shape) != 2 for t in tensors):
            raise ValueError("concat_cols requires a non-empty list of matrices")
        rows = tensors[0].shape[0]
        if any(t.shape[0] != rows for t in tensors):
            raise ValueError("All matrices must have the same row count")
        widths = [t.shape[1] for t in tensors]
        data = []
        for r in range(rows):
            for t in tensors:
                width = t.shape[1]
                data.extend(t.data[r * width:(r + 1) * width])
        parents = []
        offset = 0
        for tensor, width in zip(tensors, widths):
            start = offset
            def backward(grad, start=start, width=width):
                out = []
                total_width = sum(widths)
                for r in range(rows):
                    out.extend(grad[r * total_width + start:r * total_width + start + width])
                return out
            parents.append((tensor, backward))
            offset += width
        return Tensor._make((rows, sum(widths)), data, parents)

    def gather_rows(self, row_indices):
        if len(self.shape) != 2:
            raise ValueError("gather_rows requires a matrix")
        rows, width = self.shape
        chosen = list(row_indices)
        if not chosen or any(type(i) is not int or i < 0 or i >= rows for i in chosen):
            raise ValueError("Invalid row indices")
        data = [self.data[i * width + j] for i in chosen for j in range(width)]
        def backward(grad):
            out = [0.0] * len(self.data)
            for row, source in enumerate(chosen):
                for col in range(width):
                    out[source * width + col] += grad[row * width + col]
            return out
        return Tensor._make((len(chosen), width), data, ((self, backward),))

    def layer_norm_rows(self, gain, bias, eps=1e-5):
        if len(self.shape) != 2 or gain.shape != (self.shape[1],) or bias.shape != gain.shape:
            raise ValueError("layer_norm_rows expects [rows, width] plus width-sized gain and bias")
        if eps <= 0:
            raise ValueError("eps must be positive")
        rows, width = self.shape
        normalized, inv_std = [], []
        for r in range(rows):
            values = self.data[r * width:(r + 1) * width]
            mean = sum(values) / width
            centered = [v - mean for v in values]
            variance = sum(v * v for v in centered) / width
            inv = 1.0 / math.sqrt(variance + eps)
            inv_std.append(inv)
            normalized.extend(v * inv for v in centered)
        data = [normalized[i] * gain.data[i % width] + bias.data[i % width]
                for i in range(len(normalized))]

        def back_x(grad):
            out = [0.0] * len(self.data)
            for r in range(rows):
                start = r * width
                dy = [grad[start + j] * gain.data[j] for j in range(width)]
                norm = normalized[start:start + width]
                mean_dy = sum(dy) / width
                mean_dy_norm = sum(a * b for a, b in zip(dy, norm)) / width
                for j in range(width):
                    out[start + j] = inv_std[r] * (dy[j] - mean_dy - norm[j] * mean_dy_norm)
            return out

        def back_gain(grad):
            out = [0.0] * width
            for r in range(rows):
                for j in range(width):
                    out[j] += grad[r * width + j] * normalized[r * width + j]
            return out

        def back_bias(grad):
            out = [0.0] * width
            for r in range(rows):
                for j in range(width):
                    out[j] += grad[r * width + j]
            return out

        return Tensor._make(self.shape, data,
                            ((self, back_x), (gain, back_gain), (bias, back_bias)))

    def causal_softmax(self, batch_size, sequence_length):
        """Row softmax with a block-diagonal causal mask over packed sequences."""
        if len(self.shape) != 2 or self.shape[0] != self.shape[1]:
            raise ValueError("causal_softmax requires a square score matrix")
        total = self.shape[0]
        if batch_size < 1 or sequence_length < 1 or batch_size * sequence_length != total:
            raise ValueError("Batch dimensions do not match score matrix")
        probabilities = [0.0] * len(self.data)
        for row in range(total):
            base = (row // sequence_length) * sequence_length
            end = base + (row % sequence_length) + 1
            values = self.data[row * total + base:row * total + end]
            peak = max(values)
            exps = [math.exp(v - peak) for v in values]
            denom = sum(exps)
            for j, value in enumerate(exps):
                probabilities[row * total + base + j] = value / denom

        def backward(grad):
            out = [0.0] * len(self.data)
            for row in range(total):
                base = (row // sequence_length) * sequence_length
                end = base + (row % sequence_length) + 1
                start_flat = row * total
                dot = sum(grad[start_flat + j] * probabilities[start_flat + j]
                          for j in range(base, end))
                for j in range(base, end):
                    p = probabilities[start_flat + j]
                    out[start_flat + j] = p * (grad[start_flat + j] - dot)
            return out

        return Tensor._make(self.shape, probabilities, ((self, backward),))

    def __matmul__(self, other):
        if not isinstance(other, Tensor) or len(self.shape) != 2 or len(other.shape) != 2:
            raise ValueError("matmul requires two matrices")
        m, k = self.shape
        k2, n = other.shape
        if k != k2:
            raise ValueError("Incompatible matrix shapes")
        a, b = self.data, other.data
        # i-k-j order reuses each left value and walks contiguous rows.
        out = [0.0] * (m * n)
        for i in range(m):
            a_base, out_base = i * k, i * n
            for t in range(k):
                value = a[a_base + t]
                b_base = t * n
                for j in range(n):
                    out[out_base + j] += value * b[b_base + j]

        def back_a(grad):
            result = [0.0] * (m * k)
            for i in range(m):
                grad_base = i * n
                for t in range(k):
                    b_base = t * n
                    total = 0.0
                    for j in range(n):
                        total += grad[grad_base + j] * b[b_base + j]
                    result[i * k + t] = total
            return result

        def back_b(grad):
            result = [0.0] * (k * n)
            for t in range(k):
                out_base = t * n
                for i in range(m):
                    value = a[i * k + t]
                    grad_base = i * n
                    for j in range(n):
                        result[out_base + j] += value * grad[grad_base + j]
            return result

        return Tensor._make((m, n), out, ((self, back_a), (other, back_b)))

    def backward(self, gradient=None):
        if gradient is None:
            if self.shape != ():
                raise ValueError("Non-scalar output needs an explicit flat gradient")
            gradient = [1.0]
        if len(gradient) != len(self.data):
            raise ValueError("Gradient shape mismatch")
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, visited = stack.pop()
            if visited:
                order.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                stack.append((node, True))
                stack.extend((parent, False) for parent, _ in node.parents if parent.requires_grad)
        adjoints = {self: list(gradient)}
        for node in reversed(order):
            grad = adjoints.get(node, [0.0] * len(node.data))
            if node.requires_grad:
                node.grad[:] = [a + b for a, b in zip(node.grad, grad)]
            for parent, backward_fn in node.parents:
                if parent.requires_grad:
                    parent_grad = backward_fn(grad)
                    current = adjoints.get(parent, [0.0] * len(parent.data))
                    adjoints[parent] = [a + b for a, b in zip(current, parent_grad)]


def cross_entropy(logits, targets):
    """Mean next-token cross entropy for logits shaped [items, vocabulary]."""
    if len(logits.shape) != 2 or len(targets) != logits.shape[0]:
        raise ValueError("cross_entropy expects [items, vocabulary] logits and one target per item")
    rows, vocab = logits.shape
    targets = list(targets)
    if any(type(target) is not int or target < 0 or target >= vocab for target in targets):
        raise ValueError("Target token is outside the vocabulary")
    probabilities, loss = [], 0.0
    for row, target in enumerate(targets):
        values = logits.data[row * vocab:(row + 1) * vocab]
        peak = max(values)
        exps = [math.exp(v - peak) for v in values]
        denom = sum(exps)
        probabilities.extend(v / denom for v in exps)
        loss += math.log(denom) + peak - values[target]
    loss /= rows

    def backward(grad):
        scale = grad[0] / rows
        out = [p * scale for p in probabilities]
        for row, target in enumerate(targets):
            out[row * vocab + target] -= scale
        return out

    return Tensor._make((), [loss], ((logits, backward),))
