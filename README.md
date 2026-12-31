# Nexora AI

A from-scratch experimental causal transformer in pure Python (3.10+). No pretrained weights, external AI APIs or third-party ML libraries. CLI project is separate.

## Brain
- Learned token and position embeddings
- Causal multi-head self-attention, stacked blocks and feed-forward layers
- Trainable pre-layer normalization and residual connections
- Character-based BPE-style subword tokenizer trained on your own text
- Scalar automatic differentiation, clipped Adam updates
- Temperature sampling and JSON checkpoints

## Train and generate
Create a UTF-8 training.txt, then:
```sh
python nexora.py train training.txt --epochs 1 --vocab-size 256 --hidden 8 --context 8 --heads 2 --layers 1
python nexora.py generate "Hello" --length 50
```
Vocabulary size must cover all distinct training characters. Prompts must use characters seen during training. Hidden size must be divisible by heads. Use --checkpoint path.json to choose a checkpoint. Version 4 checkpoints require retraining from older versions.

This is an experimental small model, not a Qwen-class assistant. Pure Python scalar operations are slow; training is single-example and has no tensor batching or GPU acceleration. Use a small, legally usable dataset first. Larger settings cost more memory and CPU. Adam improves optimization but does not guarantee faster wall-clock training.

## CPU matrix backend and training batches
`tensor.py` provides a rectangular CPU reference matrix multiplication used by the model. `--batch-size` accumulates gradients over examples before each Adam update; it is not vectorized tensor batching. Scalar autodiff remains the bottleneck.

```sh
python nexora.py train training.txt --batch-size 4 --epochs 1
python -m unittest discover -s tests
```

## Next
Vectorized tensor operations and backward kernels, efficient batching, dataset loading, evaluation and larger-scale training. GPU acceleration is not implemented.

## Training and evaluation
Use `--batch-size 4` for gradient accumulation (not vectorized tensor batching).
The reference tensor module uses Python lists and scalar autodiff; it is not a GPU backend.

```sh
python nexora.py train training.txt --batch-size 4
python evaluation.py nexora.json heldout.txt
python -m unittest test_nexora
```

Evaluation reports next-token loss, perplexity and accuracy. Use separate held-out text with characters covered by the training vocabulary. Tests are provided; run them locally to verify your environment.

## Advanced workflows

See [quantization, output-head LoRA and pipeline documentation](docs/advanced.md) and the [end-to-end notebook](examples/01_training_lora_quantization.ipynb). These are CPU reference implementations, not accelerated integer kernels or full-model LoRA.
