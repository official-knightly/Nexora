import unittest

from nexora.inference.benchmark import benchmark_inference
from nexora.models.transformer import Nexora
from tokenizer import Tokenizer


class VersionSevenInferenceTests(unittest.TestCase):
    def make_model(self, architecture="modern"):
        text = "abababababab"
        tokenizer = Tokenizer.train(text, 2)
        model = Nexora(tokenizer.vocab, hidden=4, context=3, heads=2,
                       architecture=architecture)
        model.tokenizer = tokenizer
        return model

    def test_benchmark_reports_throughput_and_cache_estimate(self):
        model = self.make_model()
        before = model.weights
        result = benchmark_inference(model, "abab", steps=4, warmup=1)
        self.assertEqual(result["mode"], "kv-cache")
        self.assertEqual(result["measured_tokens"], 4)
        self.assertGreater(result["tokens_per_second"], 0)
        self.assertGreater(result["estimated_kv_cache_bytes"], 0)
        self.assertEqual(before, model.weights)

    def test_legacy_benchmark_uses_sliding_window(self):
        model = self.make_model("legacy")
        result = benchmark_inference(model, "abab", steps=3, warmup=0)
        self.assertEqual(result["mode"], "sliding-window")
        self.assertEqual(result["estimated_kv_cache_bytes"], 0)

    def test_benchmark_validates_arguments(self):
        model = self.make_model()
        with self.assertRaises(ValueError):
            benchmark_inference(model, "abab", steps=0)
        with self.assertRaises(ValueError):
            benchmark_inference(model, "", steps=2)


if __name__ == "__main__":
    unittest.main()
