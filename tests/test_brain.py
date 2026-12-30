"""Run with: python -m unittest discover -s tests"""
import unittest
import tempfile
from pathlib import Path
from tensor import matmul
from tokenizer import Tokenizer
from nexora import Nexora

class BrainTests(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(matmul([[1,2]], [[3],[4]]), [[11]])
        with self.assertRaises(ValueError):
            matmul([[1]], [[1],[2]])

    def test_tokenizer(self):
        text = "abababab"
        tok = Tokenizer.train(text, 8)
        self.assertEqual(tok.decode(tok.encode(text)), text)
        self.assertLess(len(tok.encode(text)), len(text))

    def test_train_save(self):
        text = "abababab"
        tok = Tokenizer.train(text, 2)
        model = Nexora(tok.vocab, hidden=4, context=2, heads=2)
        model.tokenizer = tok
        before = [p.x for p in model.params]
        model.train(text, batch_size=2)
        self.assertNotEqual(before, [p.x for p in model.params])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.json"
            model.save(path)
            loaded = Nexora.load(path)
            self.assertEqual([p.x for p in model.params], [p.x for p in loaded.params])
            self.assertEqual(len(loaded.generate("ab", 2)), 4)

if __name__ == "__main__":
    unittest.main()
