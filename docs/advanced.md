# Nexora advanced training

Nexora is a from-scratch, standard-library CPU reference transformer. It does not load pretrained weights, call external AI APIs or require third-party ML packages. Python 3.10+ is required.

## GQA model setup

New checkpoints use grouped-query attention. Query heads are set with --heads; --kv-heads controls the number of shared key/value heads and must be a positive divisor of --heads. Omitting --kv-heads selects half as many KV heads as query heads (minimum one).

~~~sh
python nexora.py train training.txt --hidden 8 --heads 4 --kv-heads 2 --context 32 --layers 1 --epochs 1
~~~

The head width must be even for RoPE. New checkpoints use format v6. Existing v4 legacy and v5 modern multi-head checkpoints load with their original dimensions.

## Dataset preparation

Use `TokenDataset(tokens, sequence_length)` to sample aligned input/next-token target windows. Pass a seeded `random.Random` instance to `sample_batch` for reproducible batches. `split_tokens(tokens, validation_fraction=0.1)` preserves token order and reserves the final contiguous segment for held-out validation; do not train on that segment.

## Training controls

~~~sh
python nexora.py train training.txt --batch-size 2 --accumulation-steps 4 --grad-clip 1.0 --schedule cosine --warmup-steps 10 --min-lr 0.0001
~~~

- Batch size is the number of sequence windows in each forward/backward pass.
- Accumulation steps combine gradients from multiple micro-batches before an optimizer update.
- Global-norm clipping scales the complete gradient vector when it exceeds --grad-clip.
- The Adam learning rate supports cosine, linear and constant schedules, optional linear warmup and a minimum learning rate.

### Validation and checkpoint recovery

~~~sh
python nexora.py train training.txt --validation-text heldout.txt --checkpoint nexora.json --epochs 5
python nexora.py train training.txt --validation-text heldout.txt --checkpoint nexora.json --resume --epochs 5
~~~

Validation reports next-token cross-entropy, perplexity and accuracy after each epoch. The model checkpoint is saved through a temporary file and atomic replacement after each completed epoch. If a process stops during an epoch, the last completed checkpoint remains available. Resume reloads model weights and tokenizer, but currently starts a fresh Adam optimizer and RNG stream; optimizer moments and exact mid-epoch progress are not checkpointed. Validation text must use characters already present in the saved tokenizer vocabulary.

Accumulation averages the gradients across the micro-batches in each update group. It reduces peak micro-batch activation requirements but does not make Python matrix multiplication faster.

## v0.7 CPU inference and benchmarking

Matrix multiplication now uses contiguous i-k-j loops. During generation, the KV cache skips repeated full-weight comparisons because weights are fixed for that call; direct cache users retain mutation checks by default.

~~~sh
python nexora.py benchmark "Hello" --checkpoint nexora.json --steps 100 --warmup 5
~~~

The benchmark reports measured tokens per second and an approximate KV-cache payload estimate, not total process memory. It performs deterministic inference without sampling or changing weights.

## Quantization

~~~sh
python advanced.py quantize base.json q8.json --bits 8
python advanced.py quantize base.json q4.json --bits 4
python advanced.py generate q8.json "Hello" --quantized --length 20
~~~

Symmetric, weight-only, single-scale quantization. Values are stored as JSON integers, not packed 4-bit bytes. JSON may not be smaller than the original; inference dequantizes to floats, so this is not an integer inference kernel or guaranteed speedup.

## Full-model LoRA

~~~sh
python advanced.py full-lora-train base.json adaptation.txt adapter.json --rank 4 --alpha 8 --epochs 1 --batch-size 1 --accumulation-steps 2
python advanced.py generate base.json "Hello" --adapter adapter.json --adapter-type full
python advanced.py merge base.json adapter.json merged.json --adapter-type full
~~~

Full-model LoRA adds an A@B low-rank delta to every attention projection (Q, K, V and output), every feed-forward projection (including SwiGLU gate), and the final language-model output projection. Embeddings and normalization parameters remain frozen, as do all base weights. The adapter optimizer uses Adam, gradient accumulation and global-norm clipping. Adapter files store the exact base-checkpoint signature; loading against changed or unrelated weights is rejected.

## QLoRA

~~~sh
python advanced.py quantize base.json base-q4.json --bits 4
python advanced.py qlora-train base-q4.json adaptation.txt qlora.json --rank 4 --alpha 8 --epochs 1
python advanced.py generate base-q4.json "Hello" --quantized --adapter qlora.json --adapter-type qlora
~~~

QLoRA requires a checkpoint made by the Nexora 4-bit or 8-bit quantizer. The quantized base is frozen while full-model LoRA adapters train. Important limitation: this Python backend dequantizes the stored values to float for matrix operations. The current representation is JSON integer values, not packed NF4/int4, and it does not provide the memory or speed benefits of optimized GPU QLoRA kernels.

## Output-head adapter compatibility

The original output-only adapter workflow remains available through `lora-train` and `--adapter-type output`. It is retained for old adapter files and is narrower than full-model LoRA.

## Evaluate and test

~~~sh
python evaluation.py base.json heldout.txt
python -m unittest discover -s tests -v
~~~

Keep training and held-out text separate. Use small dimensions and short contexts on CPU-only machines; pure-Python matrix operations are deliberately a readable reference implementation, not a high-performance backend.
