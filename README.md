# Nexora AI

A from-scratch neural language model experiment. No pretrained weights, AI APIs, third-party ML libraries or CLI package. Python 3.10+ standard library only.

## Current brain
A character vocabulary, learned embeddings, tanh hidden layer, softmax next-character prediction, manual backpropagation and SGD, sampling, and JSON checkpoints. This is a small first milestone, **not a transformer or a production chatbot**. It only sees the previous character; output quality is limited. Training starts with random weights each time.

## Try it
Create a UTF-8 text file with training material you have permission to use (for example, `training.txt`).

```sh
python nexora.py train training.txt --epochs 5
python nexora.py generate "Hello" --length 100
```

The final character of the prompt must occur in the training text. Checkpoints default to `nexora.json`. Use `--checkpoint` to choose another path. Large corpora are slow in pure Python.

## Next
Extend the context window and implement attention, a transformer, and more efficient training. The separate CLI is not part of this repository.
