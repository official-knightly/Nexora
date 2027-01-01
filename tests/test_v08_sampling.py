import random
import unittest
from nexora.inference.sampling import sample_token


class SamplingTests(unittest.TestCase):
    def test_greedy(self):
        self.assertEqual(sample_token([1, 3, 2], random.Random(1), temperature=0), 1)

    def test_top_k(self):
        for seed in range(10):
            self.assertEqual(sample_token([1, 3, 2], random.Random(seed), top_k=1), 1)

    def test_nucleus(self):
        self.assertEqual(sample_token([10, 0, 0], random.Random(2), top_p=0.5), 0)

    def test_penalty(self):
        self.assertEqual(sample_token([4, 3], random.Random(1), temperature=0,
                                      repetition_penalty=2, recent=[0]), 1)

    def test_seed(self):
        a, b = random.Random(42), random.Random(42)
        self.assertEqual([sample_token([1, 2, 3], a) for _ in range(20)],
                         [sample_token([1, 2, 3], b) for _ in range(20)])

    def test_invalid(self):
        for options in ({"temperature": -1}, {"top_k": -1}, {"top_p": 0},
                        {"repetition_penalty": 0.5}):
            with self.assertRaises(ValueError):
                sample_token([1, 2], random.Random(1), **options)


if __name__ == "__main__":
    unittest.main()
