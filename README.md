# Nexora AI

A from-scratch experimental causal transformer in pure Python (3.10+). No pretrained weights, external AI APIs or third-party ML libraries. The CLI remains separate from the brain.

## Brain

- Learned token embeddings and rotary position embeddings (RoPE)
- Multi-head causal self-attention with a strict block-diagonal causal mask
- Residual blocks, trainable RMSNorm and SwiGLU feed-forward layers
- Inference KV cache for modern models, with sliding-window rebuild on rollover
- A dependency-free dense tensor engine with reverse-mode autodiff
- Vectorized mini-batches of independent training sequences
- Character/BPE-style tokenizer trained on your own text
- Adam updates, temperature sampling and JSON checkpoints

## Train and generate

Create a UTF-8 training.txt, then run:

~~~sh
python nexora.py train training.txt --epochs 1 --vocab-size 256 --hidden 8 --context 8 --heads 2 --layers 1 --batch-size 4
python nexora.py generate "Hello" --length 50
~~~

Vocabulary size must cover all distinct training characters. Prompts must use characters seen during training. Hidden size must be divisible by the number of heads, and each head must have even width for RoPE. Use --checkpoint path.json to choose a checkpoint. Version 5 checkpoints record the architecture. Version 4 checkpoints load using the legacy LayerNorm/tanh architecture; new models use the modern architecture by default.

## Tensor backend

nexora/core/dense.py provides dense matrices, matrix multiplication, broadcasting, row gather/slicing, row-wise LayerNorm and RMSNorm, RoPE, SiLU, causal masked softmax, cross-entropy and reverse-mode autodiff. The transformer now uses this backend for its forward pass and backpropagation.

--batch-size is the number of independent sequence windows processed together in one tensor graph. Attention is masked both causally and between packed sequences. This is real tensor batching, not gradient accumulation. The engine is a pure-Python CPU reference implementation; it is not a GPU backend.

~~~sh
python nexora.py train training.txt --batch-size 4 --epochs 1
python evaluation.py nexora.json heldout.txt
python -m unittest discover -s tests -v
~~~

## Cached inference

Modern models use a KV cache during generation. For token-by-token inference:

~~~python
cache = model.new_cache()
logits = cache.prefill(token_ids)
logits = cache.append(next_token_id)
~~~

The cache is single-sequence and inference-only. It rebuilds when weights change or the context window rolls over. Legacy checkpoints use uncached generation. The reference backend remains CPU-only; cache bookkeeping and weight-change checks add overhead.

## Advanced workflows

See docs/advanced.md and the end-to-end notebook in examples/. Quantization remains weight-only JSON storage that dequantizes to float for inference. LoRA updates only the output projection. These are reference implementations, not packed integer kernels or full-model LoRA.

## Limits

Nexora is an experimental small model, not a Qwen-class assistant. Pure Python matrix operations are much slower than optimized native tensor libraries. Start with small datasets and dimensions, especially on low-memory CPUs. No GPU acceleration, distributed training, pretrained weights or external model APIs are used.
