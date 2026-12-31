# Nexora v0.2: dense tensor foundation

The new `nexora.core.dense.Tensor` is a standard-library CPU reference engine. It stores rectangular arrays in row-major order and records tensor-level reverse-mode differentiation.

```python
from nexora.core.dense import Tensor
x = Tensor([[1, 2], [3, 4]], requires_grad=True)
w = Tensor([[2], [1]], requires_grad=True)
loss = (x @ w).sum()
loss.backward()
print(x.grad, w.grad)
```

## Supported
- Rectangular tensors of arbitrary rank, including scalars.
- Elementwise addition and multiplication, scalar broadcasting, subtraction.
- 2D matrix multiplication with gradients for both operands.
- Reshape, sum, mean, tanh, exp and log.
- Shared computation graphs, gradient accumulation and zero_grad.

Gradients are flat row-major lists. Non-scalar backward requires a flat gradient seed. Only scalar broadcasting is supported; general broadcasting and batched matmul are not yet implemented. Do not mutate data between forward and backward.

## Integration status
The existing transformer, LoRA, quantization and CLI still use the scalar reference engine. The new tensor engine is a foundation, not yet a replacement training backend. No GPU or native vectorized kernels are included. Python loops can still be slow.

## Verify
Run `python -m unittest discover -s tests` from the repository root. Next steps: batched matrix multiplication, stable softmax and cross-entropy, embedding lookup and gradient scatter, layer normalization, causal attention, then migrate the transformer and compare gradients and outputs against the scalar reference.
