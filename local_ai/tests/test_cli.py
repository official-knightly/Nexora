import contextlib
import io
import unittest

from local_ai.cli import SearchBot
from local_ai.gemini_web import GeminiWebError


class FakeAssistant:
    def __init__(self, answer):
        self.answer = answer

    def answer_locally(self, question):
        return self.answer


class FakeKnowledge:
    def __init__(self, answer=None):
        self.result = answer
        self.entries = []
        self.taught = []

    def answer(self, question):
        return self.result

    def teach(self, question, answer):
        self.taught.append((question, answer))
        self.entries.append({"question": question, "answer": answer})
        return len(self.entries)


class FakeGemini:
    driver = object()

    def __init__(self, answer="Gemini answer"):
        self.result = answer
        self.seen = None
        self.closed = False

    def answer(self, question, context):
        self.seen = (question, context)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def close(self):
        self.closed = True


class SearchBotTests(unittest.TestCase):
    def test_known_local_answer_does_not_open_browser_or_search(self):
        bot = SearchBot(
            assistant=FakeAssistant("local response"),
            knowledge=FakeKnowledge(),
            researcher=lambda *args: self.fail("unexpected web research"),
            gemini_factory=lambda: self.fail("unexpected browser"),
        )

        with contextlib.redirect_stdout(io.StringIO()):
            answer = bot.answer("hello")

        self.assertEqual(answer, ("Local", "local response"))

    def test_known_learned_answer_is_used_before_classifier(self):
        bot = SearchBot(
            assistant=FakeAssistant(None),
            knowledge=FakeKnowledge("saved local answer"),
            researcher=lambda *args: self.fail("unexpected web research"),
            gemini_factory=lambda: self.fail("unexpected browser"),
        )

        answer = bot.answer("a question I taught earlier")

        self.assertEqual(answer, ("Learned", "saved local answer"))

    def test_unknown_question_is_researched_and_sent_to_gemini(self):
        gemini = FakeGemini()
        research_calls = []

        def researcher(question, driver):
            research_calls.append((question, driver))
            return "Research excerpt with a source URL."

        bot = SearchBot(
            assistant=FakeAssistant(None),
            knowledge=FakeKnowledge(),
            researcher=researcher,
            gemini_factory=lambda: gemini,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            answer = bot.answer("an unfamiliar question")

        self.assertEqual(answer, ("Gemini", "Gemini answer"))
        self.assertEqual(research_calls, [("an unfamiliar question", gemini.driver)])
        self.assertEqual(
            gemini.seen,
            ("an unfamiliar question", "Research excerpt with a source URL."),
        )

    def test_force_research_bypasses_a_local_match(self):
        gemini = FakeGemini()
        calls = []
        bot = SearchBot(
            assistant=FakeAssistant("local response"),
            knowledge=FakeKnowledge("saved response"),
            researcher=lambda question, driver: calls.append(question) or "sources",
            gemini_factory=lambda: gemini,
        )

        with contextlib.redirect_stdout(io.StringIO()):
            answer = bot.answer("known question", force_research=True)

        self.assertEqual(answer, ("Gemini", "Gemini answer"))
        self.assertEqual(calls, ["known question"])

    def test_gemini_browser_startup_failure_falls_back_to_google_research(self):
        research_calls = []

        def failing_browser():
            raise GeminiWebError("Chrome could not start")

        def researcher(question, driver):
            research_calls.append((question, driver))
            return "Google source excerpts"

        bot = SearchBot(
            assistant=FakeAssistant(None),
            knowledge=FakeKnowledge(),
            researcher=researcher,
            gemini_factory=failing_browser,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            answer = bot.answer("question")

        self.assertEqual(answer, ("Google research only", "Google source excerpts"))
        self.assertEqual(research_calls, [("question", None)])

    def test_last_gemini_answer_can_be_remembered_locally(self):
        gemini = FakeGemini("A saved answer")
        knowledge = FakeKnowledge()
        bot = SearchBot(
            assistant=FakeAssistant(None),
            knowledge=knowledge,
            researcher=lambda question, driver: "source notes",
            gemini_factory=lambda: gemini,
        )

        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(bot.answer("What is Searchbot?"), ("Gemini", "A saved answer"))

        self.assertTrue(bot.remember_last_answer())
        self.assertEqual(
            knowledge.taught,
            [("What is Searchbot?", "A saved answer")],
        )
        self.assertFalse(bot.remember_last_answer())

    def test_gemini_ui_failure_returns_google_research(self):
        gemini = FakeGemini(GeminiWebError("Gemini page changed"))
        bot = SearchBot(
            assistant=FakeAssistant(None),
            knowledge=FakeKnowledge(),
            researcher=lambda question, driver: "Google source excerpts",
            gemini_factory=lambda: gemini,
        )

        with contextlib.redirect_stdout(io.StringIO()):
            answer = bot.answer("question")

        self.assertEqual(answer, ("Google research only", "Google source excerpts"))


if __name__ == "__main__":
    unittest.main()
