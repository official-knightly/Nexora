# Nexora AI

A tiny, from-scratch character transformer in pure Python (3.10+). No pretrained models, external AI APIs, or third-party ML libraries. The CLI project is separate.

## Brain
- Character vocabulary and learned token and position embeddings
- Causal multi-head self-attention and configurable stacked blocks
- Feed-forward layers, residual connections and next-character prediction
- Manual scalar automatic differentiation, gradient clipping and SGD
- Temperature sampling and JSON checkpoints

This is an experimental transformer, not a production LLM. It has no layer normalization or batching yet. Pure Python training is slow; start with a small text file you have permission to use. No pretrained knowledge is included.

## Train and generate

Create a UTF-8 `training.txt`, then:

```sh
python nexora.py train training.txt --epochs 1 --hidden 8 --context 8 --heads 2 --layers 1
python nexora.py generate "Hello" --length 50
```

The prompt must use characters present in training. Choose a different checkpoint with `--checkpoint path.json`. Old version checkpoints are incompatible; retrain. Larger settings increase CPU and memory use. Hidden size must be divisible by heads.

## Next
Layer normalization, better tokenization, efficient tensor operations and batching.
