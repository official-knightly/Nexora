import math
import tempfile
import unittest
from pathlib import Path

from nexora.core.dense import Tensor, cross_entropy
from nexora.models.transformer import Nexora
from tokenizer import Tokenizer


class TensorTransformerTests(unittest.TestCase):
    def setUp(self):
        self.text = "abababab"
        self.tokenizer = Tokenizer.train(self.text, 2)

    def make_model(self):
        model = Nexora(self.tokenizer.vocab, hidden=4, context=3, heads=2, layers=1)
        model.tokenizer = self.tokenizer
        return model

    def test_causal_softmax_is_block_diagonal(self):
        scores = Tensor([
            [0, 0, 500, 500],
            [0, 0, 500, 500],
            [500, 500, 0, 500],
            [500, 500, 0, 0],
        ], requires_grad=True)
        probabilities = scores.causal_softmax(batch_size=2, sequence_length=2)
        self.assertEqual(probabilities.shape, (4, 4))
        self.assertEqual(probabilities.data[1], 0.0)
        self.assertEqual(probabilities.data[2], 0.0)
        self.assertEqual(probabilities.data[3], 0.0)
        self.assertEqual(probabilities.data[8], 0.0)
        self.assertEqual(probabilities.data[9], 0.0)
        self.assertEqual(probabilities.data[11], 0.0)
        self.assertAlmostEqual(sum(probabilities.data[0:4]), 1.0)
        self.assertAlmostEqual(sum(probabilities.data[8:12]), 1.0)

    def test_batched_transformer_backpropagates(self):
        model = self.make_model()
        ids = self.tokenizer.encode(self.text)
        inputs = ids[:3] + ids[1:4]
        targets = ids[1:4] + ids[2:5]
        logits = model.forward_batch(inputs, batch_size=2, sequence_length=3)
        self.assertEqual(logits.shape, (6, len(self.tokenizer.vocab)))
        loss = cross_entropy(logits, targets)
        self.assertTrue(math.isfinite(loss.item()))
        model.zero_grad()
        loss = cross_entropy(model.forward_batch(inputs, 2, 3), targets)
        loss.backward()
        self.assertTrue(any(abs(value) > 0 for tensor in model._weight_tensors for value in tensor.grad))

    def test_training_updates_dense_weights_and_checkpoint_roundtrips(self):
        model = self.make_model()
        before = model.weights
        model.train(self.text, epochs=1, lr=0.01, batch_size=2)
        self.assertNotEqual(before, model.weights)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nexora.json"
            model.save(path)
            loaded = Nexora.load(path)
            self.assertEqual(model.weights, loaded.weights)
            self.assertEqual(loaded.generate("ab", length=2)[:2], "ab")
            self.assertEqual(loaded.forward(self.tokenizer.encode("ab")).shape,
                             (len(self.tokenizer.vocab),))


if __name__ == "__main__":
    unittest.main()
