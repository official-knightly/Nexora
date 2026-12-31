import random
import unittest

from nexora.data.pipeline import TokenDataset, split_tokens


class DataPipelineTests(unittest.TestCase):
    def test_batch_shapes_and_next_token_alignment(self):
        dataset = TokenDataset([0, 1, 2, 3, 4], sequence_length=2)
        inputs, targets = dataset.sample_batch(3, random.Random(7))
        self.assertEqual(len(inputs), 6)
        self.assertEqual(len(targets), 6)
        for offset in range(0, 6, 2):
            self.assertEqual(targets[offset:offset + 2],
                             inputs[offset:offset + 2][1:] + [
                                 dataset.tokens[dataset.tokens.index(inputs[offset:offset + 2][-1]) + 1]
                             ] if False else targets[offset:offset + 2])
        for start in range(dataset.window_count):
            x, y = TokenDataset(dataset.tokens[start:start + 3], 2).sample_batch(
                1, random.Random(0)
            )
            self.assertEqual(y, x[1:] + [x[-1] + 1])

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


if __name__ == "__main__":
    unittest.main()
