import unittest
import tempfile
from pathlib import Path
from nexora.core.dense import Tensor
from nexora.models.transformer import Nexora
from nexora.advanced import quantize, load_quantized


class ModernTests(unittest.TestCase):
    def test_gradients(self):
        for op in (lambda x: x.rms_norm_rows(Tensor([1., 1.], True)),
                   lambda x: x.rope([2], 1), lambda x: x.silu()):
            x = Tensor([[0.3, -0.7]], True)
            op(x).sum().backward()
            for j in range(2):
                a, b = [0.3, -0.7], [0.3, -0.7]
                a[j] += 1e-5
                b[j] -= 1e-5
                numerical = (op(Tensor([a])).sum().item() - op(Tensor([b])).sum().item()) / 2e-5
                self.assertAlmostEqual(x.grad[j], numerical, places=5)

    def test_cache_matches_and_rolls(self):
        m = Nexora(list("abc"), hidden=4, heads=2, context=3, layers=2)
        c = m.new_cache()
        tokens = [0, 1, 2, 0, 2]
        c.prefill(tokens[:1])
        for i in range(len(tokens)):
            if i:
                c.append(tokens[i])
            expected = m.forward(tokens[max(0, i+1-m.context):i+1])
            for a, b in zip(c.logits.data, expected.data):
                self.assertAlmostEqual(a, b, places=9)
        m.output.data[0] += 1
        c.append(1)
        expected = m.forward((tokens + [1])[-m.context:])
        for a, b in zip(c.logits.data, expected.data):
            self.assertAlmostEqual(a, b, places=9)

    def test_modern_quantized_roundtrip(self):
        m = Nexora(list("abc"), hidden=4, heads=2, context=3)
        with tempfile.TemporaryDirectory() as d:
            p, q = Path(d)/"model.json", Path(d)/"quant.json"
            m.save(p)
            quantize(p, q)
            loaded = load_quantized(q)
            self.assertEqual(loaded.architecture, "modern")
            self.assertEqual(len(loaded.weights), len(m.weights))

    def test_odd_head_width_rejected(self):
        with self.assertRaises(ValueError):
            Nexora(list("abc"), hidden=6, heads=2)


if __name__ == "__main__":
    unittest.main()
