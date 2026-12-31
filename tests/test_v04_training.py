import tempfile
import unittest
from pathlib import Path

from tokenizer import Tokenizer
from nexora.models.transformer import Nexora, _grouped_kv_head
from nexora.advanced import (
    FullModelLoRA, QLoRA, quantize, load_quantized,
)


class VersionFourTests(unittest.TestCase):
    def make_model(self):
        model = Nexora(list("abc"), hidden=4, context=3, heads=2, layers=1)
        model.tokenizer = Tokenizer(list("abc"))
        return model

    def test_grouped_query_head_mapping_is_contiguous(self):
        self.assertEqual([_grouped_kv_head(i, 4, 2) for i in range(4)], [0, 0, 1, 1])
        self.assertEqual([_grouped_kv_head(i, 6, 2) for i in range(6)], [0, 0, 0, 1, 1, 1])

    def test_grouped_query_shapes_and_cache_match(self):
        model = Nexora(list("abc"), hidden=8, context=4, heads=4, layers=2)
        self.assertEqual(model.kv_heads, 2)
        self.assertEqual(model.blocks[0][0].shape, (8, 8))
        self.assertEqual(model.blocks[0][1].shape, (8, 4))
        cache = model.new_cache()
        tokens = [0, 1, 2, 0, 1]
        cache.prefill(tokens[:1])
        for index, token in enumerate(tokens):
            if index:
                cache.append(token)
            expected = model.forward(tokens[max(0, index + 1 - model.context):index + 1])
            for actual, target in zip(cache.logits.data, expected.data):
                self.assertAlmostEqual(actual, target, places=9)

    def test_gradient_accumulation_scheduler_and_clipping(self):
        model = self.make_model()
        before = model.weights
        model.train(
            "abcabcabcabc", epochs=2, lr=0.01, batch_size=1,
            accumulation_steps=2, grad_clip=0.5, schedule="cosine",
            warmup_steps=1, min_lr=0.001,
        )
        self.assertNotEqual(before, model.weights)

    def test_invalid_optimizer_settings_rejected(self):
        model = self.make_model()
        with self.assertRaises(ValueError):
            model.train("abcabc", accumulation_steps=0)
        with self.assertRaises(ValueError):
            model.train("abcabc", schedule="mystery")

    def test_full_model_lora_freezes_base_saves_and_merges(self):
        model = self.make_model()
        before = model.weights
        adapter = FullModelLoRA(model, rank=2)
        self.assertGreater(len(adapter.deltas), 1)
        adapter.train("abcabcabc", epochs=2, lr=0.02, batch_size=1,
                      accumulation_steps=2, grad_clip=1.0)
        self.assertEqual(before, model.weights)
        plain = model.forward([0, 1, 2]).data
        tuned = adapter.generate("ab", length=2)
        self.assertTrue(tuned.startswith("ab"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.json"
            adapter.save(path)
            loaded = FullModelLoRA.load(model, path)
            with loaded.activate():
                adapted = model.forward([0, 1, 2]).data
            self.assertNotEqual(plain, adapted)
            loaded.merge()
            self.assertNotEqual(before, model.weights)
            with self.assertRaises(ValueError):
                loaded.merge()

    def test_adapter_rejects_wrong_base(self):
        model = self.make_model()
        adapter = FullModelLoRA(model, rank=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.json"
            adapter.save(path)
            different = self.make_model()
            different.output.data[0] += 0.1
            with self.assertRaises(ValueError):
                FullModelLoRA.load(different, path)

    def test_qlora_on_quantized_modern_base(self):
        model = self.make_model()
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "base.json"
            quantized = Path(directory) / "base-q4.json"
            adapter_path = Path(directory) / "qlora.json"
            model.save(source)
            quantize(source, quantized, bits=4)
            frozen = load_quantized(quantized)
            self.assertEqual(frozen._quantization_bits, 4)
            before = frozen.weights
            adapter = QLoRA(frozen, rank=1, alpha=2.0)
            adapter.train("abcabcabc", epochs=1, lr=0.01)
            self.assertEqual(before, frozen.weights)
            adapter.save(adapter_path)
            loaded = QLoRA.load(frozen, adapter_path)
            self.assertTrue(loaded.generate("ab", length=1).startswith("ab"))

    def test_qlora_requires_quantized_base(self):
        with self.assertRaises(ValueError):
            QLoRA(self.make_model())


if __name__ == "__main__":
    unittest.main()
