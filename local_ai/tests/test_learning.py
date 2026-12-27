import json
import tempfile
import unittest
from pathlib import Path

from local_ai.learning import LocalKnowledge


class LocalKnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "knowledge.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_teaches_persists_and_retrieves_exact_question(self):
        knowledge = LocalKnowledge(self.path)
        count = knowledge.teach(
            "What is Searchbot?",
            "Searchbot is my local research assistant.",
        )

        reloaded = LocalKnowledge(self.path)
        self.assertEqual(count, 1)
        self.assertEqual(
            reloaded.answer("What is Searchbot?"),
            "Searchbot is my local research assistant.",
        )

    def test_teaching_same_question_updates_instead_of_duplicating(self):
        knowledge = LocalKnowledge(self.path)
        knowledge.teach("What is Searchbot?", "An early answer.")
        count = knowledge.teach("what is searchbot", "The corrected answer.")

        self.assertEqual(count, 1)
        self.assertEqual(len(knowledge.entries), 1)
        self.assertEqual(knowledge.answer("What is Searchbot?"), "The corrected answer.")

    def test_unrelated_question_does_not_return_saved_answer(self):
        knowledge = LocalKnowledge(self.path)
        knowledge.teach("What is Searchbot?", "A research assistant.")

        self.assertIsNone(knowledge.answer("Explain photosynthesis in plants."))

    def test_empty_or_too_short_questions_are_rejected(self):
        knowledge = LocalKnowledge(self.path)
        with self.assertRaises(ValueError):
            knowledge.teach("?", "An answer.")

    def test_file_is_valid_json(self):
        knowledge = LocalKnowledge(self.path)
        knowledge.teach("What is Searchbot?", "A research assistant.")
        payload = json.loads(self.path.read_text(encoding="utf-8"))

        self.assertEqual(payload["version"], LocalKnowledge.VERSION)
        self.assertEqual(len(payload["entries"]), 1)


if __name__ == "__main__":
    unittest.main()
