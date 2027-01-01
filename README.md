# Nexora AI

**Version:** 0.8.0

A from-scratch experimental causal transformer in pure Python (3.10+). No pretrained weights, external AI APIs or third-party ML libraries. The CLI remains separate from the brain.

## Brain

- Learned token embeddings and rotary position embeddings (RoPE)
- Grouped-query causal attention (GQA): fewer shared key/value heads than query heads
- Residual blocks, trainable RMSNorm and SwiGLU feed-forward layers
- Inference KV cache with sliding-window rebuild on context rollover
- Optimized dependency-free CPU matrix multiplication
- Lower per-token KV-cache overhead during generation
- Built-in inference throughput benchmark
- Dependency-free dense tensor engine with reverse-mode autodiff
- Mini-batched training with gradient accumulation and global-norm clipping
- Adam optimizer with warmup and cosine, linear or constant learning-rate schedules
- Character/BPE-style tokenizer trained on your own text
- JSON checkpoints with legacy v4/v5 loading support; new checkpoints use v6

## Generation controls (v0.8)

```sh
python nexora.py generate "Hello" --length 50 --temperature 0.8 --top-k 20 --top-p 0.9 --repetition-penalty 1.2 --seed 42
```

Temperature 0 selects the highest adjusted logit (greedy decoding).
Top-k 0 disables the candidate limit; top-p 1 disables nucleus filtering.
The repetition penalty defaults to 1 (off) and applies to tokens in the
current context window. A seed makes sampling reproducible for the same
checkpoint and prompt. Defaults preserve the previous sampling behavior.
These controls change decoding, not the model's learned knowledge.

## Data pipeline

`nexora.data.TokenDataset` creates deterministic, independently sampled next-token windows from encoded token streams. `split_tokens` makes an ordered, contiguous train/validation split so validation text stays separate from training text. Both utilities use only the Python standard library. The training loop now uses this shared dataset sampler instead of maintaining its own window-sampling logic.

## Train and generate

Create a UTF-8 training.txt, then run:

~~~sh
python nexora.py train training.txt --epochs 1 --vocab-size 256 --hidden 8 --context 8 --heads 2 --kv-heads 1 --layers 1 --batch-size 4 --accumulation-steps 2 --grad-clip 1.0 --schedule cosine --warmup-steps 2
python nexora.py generate "Hello" --length 50
python nexora.py benchmark "Hello" --steps 100 --warmup 5
~~~

Vocabulary size must cover all distinct training characters. Prompts must use characters seen during training. Hidden size must be divisible by query heads, and each head must have even width for RoPE. --kv-heads must divide --heads; the default modern configuration uses half as many KV heads as query heads (at least one). Use --checkpoint path.json to choose a checkpoint.

Validation and checkpoint recovery are available directly in the training command:

~~~sh
python nexora.py train training.txt --validation-text heldout.txt --checkpoint nexora.json --epochs 5
python nexora.py train training.txt --validation-text heldout.txt --checkpoint nexora.json --resume --epochs 5
~~~

A completed epoch prints training loss and, when held-out text is supplied, validation loss, perplexity and next-token accuracy. The checkpoint is written atomically after each completed epoch, so an interrupted run leaves the previous completed-epoch checkpoint intact. `--resume` reloads that model and continues training with a fresh optimizer state; it does not restore Adam moments or the exact random-number-generator position. Keep held-out text separate from the training file and ensure it uses the model's existing vocabulary.

Batch size is the number of independent sequence windows in one tensor graph. Accumulation steps combine gradients from multiple micro-batches before one optimizer update. Gradient clipping uses the global L2 norm. The learning-rate schedule supports cosine, linear and constant decay with optional warmup and min-lr.

~~~sh
python evaluation.py nexora.json heldout.txt
python -m unittest discover -s tests -v
~~~

## v0.7 CPU inference

The dense matrix kernel uses contiguous i-k-j loops. Generation skips repeated full-weight comparisons while the model remains fixed during one generation call; direct KV-cache users retain mutation checks by default.

Run a deterministic throughput check:

~~~sh
python nexora.py benchmark "Hello" --checkpoint nexora.json --steps 100 --warmup 5
~~~

The report includes tokens/second and an approximate KV-cache payload size. This is not total process RAM; results depend on model dimensions, Python version and CPU load.

## Full-model LoRA and QLoRA

Full-model LoRA adds trainable low-rank updates to every attention, feed-forward and output projection while freezing the base weights.

~~~sh
python advanced.py full-lora-train nexora.json adaptation.txt adapter.json --rank 4 --alpha 8 --epochs 1 --batch-size 1 --accumulation-steps 2
python advanced.py generate nexora.json "Hello" --adapter adapter.json --adapter-type full
python advanced.py merge nexora.json adapter.json merged.json --adapter-type full
~~~

QLoRA trains the same adapters on a frozen 4-bit or 8-bit quantized checkpoint:

~~~sh
python advanced.py quantize nexora.json nexora-q4.json --bits 4
python advanced.py qlora-train nexora-q4.json adaptation.txt qlora.json --rank 4 --alpha 8
python advanced.py generate nexora-q4.json "Hello" --quantized --adapter qlora.json --adapter-type qlora
~~~

Adapter files are tied to a SHA-256 signature of the exact base weights and model configuration. This prevents accidentally applying an adapter to a different checkpoint. Adapters can be saved separately or merged into a copy of their matching base.

## Quantization limits

The current quantizer stores symmetric weight-only 4-bit or 8-bit integer values in JSON and dequantizes them to Python floats for computation. It is not packed int4 storage, NF4, a fused quantized kernel or a memory-efficient low-bit compute backend. QLoRA is therefore a functional frozen-quantized-base adapter workflow, not GPU-style optimized QLoRA. It does not add a GPU backend.

## Tensor backend

nexora/core/dense.py provides dense matrices, matrix multiplication, broadcasting, row gather/slicing, row-wise LayerNorm and RMSNorm, RoPE, SiLU, causal masked softmax, cross-entropy and reverse-mode autodiff. All core operations remain a pure-Python CPU reference implementation.

## Limits

Nexora is an experimental small model, not a Qwen-class assistant. Pure Python matrix operations are much slower than optimized native tensor libraries. Start with small datasets and dimensions, especially on low-memory CPUs. No GPU acceleration, distributed training, pretrained weights or external model APIs are used.
