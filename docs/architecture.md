# Architecture

Nexora is a GPT-style causal transformer implemented from scratch. The model path uses the built-in dense CPU tensor engine and reverse-mode autodiff.

## Forward path

1. Token and learned position embeddings are gathered into packed mini-batches.
2. Each transformer block applies row-wise LayerNorm.
3. Query, key and value projections are split into attention heads.
4. Attention uses a causal mask and a block-diagonal mask so packed sequences cannot see one another.
5. The attention output and feed-forward output are added through residual connections.
6. A final projection produces next-token logits for every sequence position.

## Training

The batch dimension packs independent windows into one matrix graph. Cross-entropy is computed across all target positions, one backward pass calculates tensor gradients, and Adam updates the dense parameters. The batch-size argument is the number of sequences processed together, not gradient accumulation.

The implementation uses Python lists and the standard library only. It is a CPU reference backend, not GPU acceleration. No external model weights or APIs are loaded.
