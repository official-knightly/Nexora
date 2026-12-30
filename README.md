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

## Next
Batched tensor operations, efficient kernels, dataset loading, evaluation and larger-scale training.
