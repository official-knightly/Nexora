import random
import unittest

from nexora.inference.sampling import sample_token


class SamplingTests(unittest.TestCase):
    def test_top_k_one_selects_highest_logit(self):
        self.assertEqual(sample_token([0.0, 3.0, 1.0], random.Random(1), top_k=1), 1)

    def test_small_top_p_keeps_highest_probability_token(self):
        for seed in range(10):
            self.assertEqual(sample_token([0.0, 8.0, 1.0], random.Random(seed), top_p=0.01), 1)

    def test_repetition_penalty_changes_repeated_token_preference(self):
        logits = [2.0, 1.9]
        plain = sample_token(logits, random.Random(2), top_k=1)
        penalized = sample_token(logits, random.Random(2), top_k=1,
                                 repetition_penalty=2.0, recent_tokens=[0])
        self.assertEqual(plain, 0)
        self.assertEqual(penalized, 1)

    def test_invalid_settings_are_rejected(self):
        for kwargs in ({"temperature": 0}, {"top_k": -1}, {"top_p": 0},
                       {"top_p": 1.1}, {"repetition_penalty": 0},
                       {"recent_tokens": [9]}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    sample_token([1.0, 0.0], random.Random(0), **kwargs)

    def test_seeded_sampling_is_deterministic(self):
        a = sample_token([1, 2, 3], random.Random(44), temperature=0.8, top_p=0.9)
        b = sample_token([1, 2, 3], random.Random(44), temperature=0.8, top_p=0.9)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
