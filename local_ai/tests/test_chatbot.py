import json
import tempfile
import unittest
from pathlib import Path

from local_ai.chatbot import LocalAssistant


class LocalAssistantTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.data_path = self.root / "intents.json"
        self.model_path = self.root / "model.json"
        self.data_path.write_text(
            json.dumps(
                {
                    "fallback_responses": ["I do not know that."],
                    "intents": [
                        {
                            "tag": "greeting",
                            "examples": ["hello there", "hi friend", "good morning"],
                            "responses": ["Hello!"],
                        },
                        {
                            "tag": "farewell",
                            "examples": ["goodbye friend", "see you later", "bye now"],
                            "responses": ["Goodbye!"],
                        },
                        {
                            "tag": "capabilities",
                            "examples": [
                                "what can you do",
                                "what are your features",
                                "how can you help",
                            ],
                            "responses": ["I can help."],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_assistant(self):
        return LocalAssistant(self.data_path, self.model_path)

    def test_trains_saves_and_uses_local_examples(self):
        assistant = self.make_assistant()
        self.assertTrue(self.model_path.exists())
        self.assertEqual(assistant.classify("hello")[0], "greeting")
        self.assertEqual(assistant.classify("what can you do")[0], "capabilities")
        self.assertEqual(assistant.respond("hello there"), "Hello!")
        self.assertEqual(assistant.respond("goodbye friend"), "Goodbye!")

    def test_unknown_text_uses_fallback(self):
        assistant = self.make_assistant()
        self.assertEqual(assistant.respond("zxqvblorf 918273"), "I do not know that.")

    def test_basic_calculation_is_safe_and_local(self):
        assistant = self.make_assistant()
        self.assertEqual(assistant.respond("calculate 12 * (3 + 2)"), "60")
        self.assertIn("do not know", assistant.respond("calculate 1 / 0").lower())

    def test_retrains_when_training_data_changes(self):
        assistant = self.make_assistant()
        old_hash = assistant.model["data_hash"]
        data = json.loads(self.data_path.read_text(encoding="utf-8"))
        data["intents"][0]["examples"].append("greetings friend")
        self.data_path.write_text(json.dumps(data), encoding="utf-8")

        assistant.train()

        self.assertNotEqual(assistant.model["data_hash"], old_hash)
        self.assertEqual(assistant.model["document_count"], 10)

    def test_live_topics_are_left_for_web_research(self):
        package_data = Path(__file__).resolve().parents[1] / "data" / "intents.json"
        assistant = LocalAssistant(package_data, self.model_path)

        self.assertIsNone(assistant.answer_locally("what is the weather"))
        self.assertIsNone(assistant.answer_locally("latest news today"))
        self.assertIsNotNone(assistant.answer_locally("what is today's date"))


if __name__ == "__main__":
    unittest.main()
