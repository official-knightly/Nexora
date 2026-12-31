import random
import unittest

from nexora.data.pipeline import TokenDataset, split_tokens


class DataPipelineTests(unittest.TestCase):
    def test_batch_shapes_and_next_token_alignment(self):
        tokens = [0, 1, 2, 3, 4]
        dataset = TokenDataset(tokens, sequence_length=2)
        seed = 7
        inputs, targets = dataset.sample_batch(3, random.Random(seed))
        rng = random.Random(seed)
        starts = [rng.randrange(dataset.window_count) for _ in range(3)]
        expected_inputs = [token for start in starts for token in tokens[start:start + 2]]
        expected_targets = [token for start in starts for token in tokens[start + 1:start + 3]]
        self.assertEqual(inputs, expected_inputs)
        self.assertEqual(targets, expected_targets)

    def test_batch_sampling_is_reproducible(self):
        dataset = TokenDataset([0, 1, 2, 3, 4, 5], 3)
        self.assertEqual(
            dataset.sample_batch(4, random.Random(12)),
            dataset.sample_batch(4, random.Random(12)),
        )

    def test_contiguous_split_has_no_overlap(self):
        train, validation = split_tokens(list(range(20)), 0.2)
        self.assertEqual(train, tuple(range(16)))
        self.assertEqual(validation, tuple(range(16, 20)))

    def test_invalid_dataset_and_split_rejected(self):
        with self.assertRaises(ValueError):
            TokenDataset([1, 2], 2)
        with self.assertRaises(ValueError):
            TokenDataset([1, -1, 2], 1)
        with self.assertRaises(ValueError):
            split_tokens([1, 2, 3], 0.2)
        with self.assertRaises(ValueError):
            TokenDataset([1, 2, 3], 0)


if __name__ == "__main__":
    unittest.main()
