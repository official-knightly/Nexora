import tempfile
import unittest
from pathlib import Path
from nexora import Nexora, Value, softmax
from tokenizer import Tokenizer
from nexora.core.tensor import matmul
from evaluation import evaluate


class NexoraTests(unittest.TestCase):
    def test_matmul(self):
        self.assertEqual(matmul([[1, 2]], [[3], [4]]), [[11]])
        with self.assertRaises(ValueError):
            matmul([[1]], [[1], [2]])

    def test_gradient(self):
        x = Value(3)
        y = x*x + x
        y.backward()
        self.assertAlmostEqual(x.grad, 7)

    def test_softmax(self):
        p = softmax([Value(1000), Value(1000)])
        self.assertAlmostEqual(sum(v.x for v in p), 1)

    def test_tokenizer(self):
        text = "abababab cab cab"
        tok = Tokenizer.train(text, 20)
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_train_and_reload(self):
        text = "hello world hello world"
        tok = Tokenizer.train(text, 20)
        model = Nexora(tok.vocab, hidden=4, context=3, heads=2)
        model.tokenizer = tok
        before = [p.x for p in model.params]
        model.train(text, epochs=1, batch_size=2)
        self.assertNotEqual(before, [p.x for p in model.params])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"model.json"
            model.save(path)
            loaded = Nexora.load(path)
            self.assertEqual([p.x for p in model.params], [p.x for p in loaded.params])
            self.assertEqual(loaded.tokenizer.decode(loaded.tokenizer.encode(text)), text)
            self.assertGreater(evaluate(loaded, text)["perplexity"], 0)


if __name__ == "__main__":
    unittest.main()
