import tempfile
import unittest
from pathlib import Path

from evaluation import evaluate
from nexora.models.transformer import Nexora
from tokenizer import Tokenizer


class VersionSixTests(unittest.TestCase):
    def make_model(self):
        text = "abababababab"
        tokenizer = Tokenizer.train(text, 2)
        model = Nexora(tokenizer.vocab, hidden=4, context=3, heads=2)
        model.tokenizer = tokenizer
        return model, text

    def test_evaluation_reports_metrics_without_mutating_weights(self):
        model, text = self.make_model()
        before = model.weights
        metrics = model.evaluate(text)
        self.assertEqual(metrics["tokens"], len(text) - 1)
        self.assertGreater(metrics["loss"], 0)
        self.assertGreater(metrics["perplexity"], 0)
        self.assertGreaterEqual(metrics["accuracy"], 0)
        self.assertLessEqual(metrics["accuracy"], 1)
        self.assertEqual(before, model.weights)
        self.assertEqual(evaluate(model, text), metrics)

    def test_training_validation_history_and_atomic_checkpoint(self):
        model, text = self.make_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latest.json"
            history = model.train(
                text, epochs=2, batch_size=2, validation_text="ababab",
                checkpoint_path=path,
            )
            self.assertEqual(len(history), 2)
            self.assertIn("validation", history[-1])
            self.assertIn("accuracy", history[-1]["validation"])
            self.assertTrue(path.exists())
            self.assertFalse(Path(str(path) + ".tmp").exists())
            loaded = Nexora.load(path)
            self.assertEqual(model.weights, loaded.weights)

    def test_validation_rejects_too_short_text(self):
        model, text = self.make_model()
        with self.assertRaises(ValueError):
            model.train(text, validation_text="a")


if __name__ == "__main__":
    unittest.main()
