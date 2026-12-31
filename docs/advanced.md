# Nexora advanced workflows

Nexora is a from-scratch, standard-library CPU reference transformer, not a pretrained assistant. No external model, API, GPU backend or third-party ML package is required. Use Python 3.10+ and small datasets: scalar autodiff is slow and memory-intensive.

## Train and evaluate
Create UTF-8 training.txt and heldout.txt. Held-out characters must occur in training.
```sh
python nexora.py train training.txt --vocab-size 256 --hidden 8 --context 8 --heads 2 --layers 1 --epochs 1 --batch-size 4 --checkpoint base.json
python evaluation.py base.json heldout.txt
python nexora.py generate "Hello" --checkpoint base.json --length 20
```
Use a prompt whose characters occur in the training text. Hidden size must be divisible by heads. Vocabulary size must cover the training alphabet. Batch size is gradient accumulation, not vectorized batching. Evaluation reports next-token loss, perplexity and accuracy. Checkpoints contain model dimensions, tokenizer and weights.

## Quantization
```sh
python advanced.py quantize base.json q8.json --bits 8
python advanced.py quantize base.json q4.json --bits 4
python advanced.py generate q8.json "Hello" --quantized --length 20
```
Symmetric, weight-only, single-scale quantization. Values are stored as JSON integers, not packed 4-bit bytes. JSON may not be smaller than the original; inference dequantizes to floats, so this is NOT an integer inference kernel or guaranteed speedup. Compare outputs against the float checkpoint.

## LoRA
```sh
python advanced.py lora-train base.json adaptation.txt adapter.json --rank 2 --alpha 4 --epochs 1
python advanced.py generate base.json "Hello" --adapter adapter.json
python advanced.py merge base.json adapter.json merged.json
python nexora.py generate "Hello" --checkpoint merged.json
```
LoRA trains only a low-rank update to the output projection, not attention or feed-forward layers. Base weights remain unchanged during adapter training. Use the same base checkpoint and tokenizer for the adapter; matching shapes alone do not guarantee matching weights. Merge into a fresh base once; merging twice applies the delta twice. Adapter training uses clipped SGD. Quantized inference also accepts --adapter, but the adapter should be trained on the matching float base.

## Pipeline and limits
1. Prepare legally usable UTF-8 text and separate training and validation sets.
2. Train the base checkpoint; evaluate on held-out text.
3. Optionally train an output-head adapter and save it separately.
4. Optionally merge the adapter into a copy of the base and quantize that copy.
5. Generate and compare quality with the float baseline.

Run tests with `python -m unittest discover -s tests`. The notebook in examples/ uses subprocesses to run the same CLI. Jupyter is optional and is not a runtime dependency. Run from the repository root. No GPU acceleration, distributed training, full-model LoRA, packed quantization, or vectorized tensor autograd is implemented yet.
