"""Installable command-line entry point for Searchbot."""

import argparse

from main import research as google_research

from .chatbot import LocalAssistant
from .gemini_web import GeminiWebClient, GeminiWebError
from .learning import LocalKnowledge
from .llm import LocalLLM, LLMUnavailable
from .voice import VoiceError, listen_once, speak


HELP = """Commands:
  /help                         Show this help
  /voice                        Switch to microphone input and spoken replies
  /text                         Switch to typed input
  /speak on|off                 Turn spoken replies on or off
  /research <question>          Search Google and ask Gemini through Chrome
  /teach <question> => <answer> Save a fact locally and index it immediately
  /remember                     Save the last Gemini answer for offline use
  /train                        Retrain the local intent model
  /status                       Show local training and memory status
  /quit                         Exit

Searchbot answers familiar topics locally. Unfamiliar or low-confidence
questions are researched with Google and sent to the Gemini website in Chrome.
No Gemini or OpenAI API key is used.
"""


class SearchBot:
    def __init__(
        self,
        assistant=None,
        researcher=None,
        gemini_factory=None,
        knowledge=None,
    ):
        self.assistant = assistant or LocalAssistant()
        self.researcher = researcher or google_research
        self.gemini_factory = gemini_factory or GeminiWebClient
        self.knowledge = knowledge or LocalKnowledge()
        self.llm = LocalLLM()
        self.gemini = None
        self.last_remote_answer = None

    def answer(self, question, force_research=False):
        if not force_research:
            learned_answer = self.knowledge.answer(question)
            if learned_answer is not None:
                return "Learned", learned_answer

            local_answer = self.assistant.answer_locally(question)
            if local_answer is not None:
                return "Local", local_answer

        if not force_research and self.llm.available:
            try:
                return "Local LLM", self.llm.answer(question)
            except LLMUnavailable as error:
                print(f"Local LLM unavailable: {error}")
        self.last_remote_answer = None
        print("Not confident from local training; searching Google and asking Gemini...")

        # Keep browser startup inside the guarded block. Chrome may be missing,
        # or the user's existing Chrome session may be unavailable.
        try:
            if self.gemini is None:
                self.gemini = self.gemini_factory()
            driver = self.gemini.driver
        except GeminiWebError as error:
            print(f"Gemini browser unavailable: {error}")
            try:
                context = self.researcher(question, None)
            except Exception as research_error:
                return (
                    "Research unavailable",
                    f"Could not open Gemini or research the web: {research_error}",
                )
            return "Google research only", context

        try:
            context = self.researcher(question, driver)
        except Exception as error:
            return "Research unavailable", f"Google research failed: {error}"

        try:
            answer = self.gemini.answer(question, context)
            self.last_remote_answer = (question, answer)
            return "Gemini", answer
        except GeminiWebError as error:
            print(f"Gemini unavailable: {error}")
            return "Google research only", context

    def train(self):
        return self.assistant.train()

    def teach(self, question, answer):
        return self.knowledge.teach(question, answer)

    def remember_last_answer(self):
        if self.last_remote_answer is None:
            return False
        question, answer = self.last_remote_answer
        self.knowledge.teach(question, answer)
        self.last_remote_answer = None
        return True

    def close(self):
        if self.gemini is not None:
            self.gemini.close()


def _print_answer(bot, question, force_research=False, speak_replies=False):
    label, answer = bot.answer(question, force_research=force_research)
    print(f"\n{label}: {answer}")
    if speak_replies:
        try:
            speak(answer)
        except VoiceError as error:
            print(f"Voice output unavailable: {error}")
            return False
    return True


def _print_status(bot):
    model = getattr(bot.assistant, "model", {})
    example_count = model.get("document_count", 0) if isinstance(model, dict) else 0
    print(f"Local training examples: {example_count}")
    print(f"Saved local knowledge entries: {len(bot.knowledge.entries)}")
    print("Online fallback: Google research + Gemini website in Chrome")


def _chat(bot, voice_mode=False):
    speak_replies = voice_mode
    print()
    print("  SEARCHBOT")
    print("  Offline-first AI  |  Local learning  |  Gemini browser fallback")
    _print_status(bot)
    print("\nSearchbot ready. Type /help for commands.")

    if voice_mode:
        print("Voice mode is on. Say 'exit' to quit or 'text mode' to switch.")
        try:
            speak("Searchbot ready.")
        except VoiceError as error:
            print(f"Voice output unavailable: {error}")
            voice_mode = False
            speak_replies = False

    while True:
        if voice_mode:
            try:
                question = listen_once()
            except VoiceError as error:
                print(f"Voice input unavailable: {error}")
                print("Switching to typed input.")
                voice_mode = False
                speak_replies = False
                continue
            print("You:", question)
        else:
            try:
                question = input("\nYou: ").strip()
            except EOFError:
                print()
                break

        command = question.strip().lower()
        if command in ("/quit", "quit", "exit", "stop listening"):
            break
        if command in ("text mode", "switch to text") and voice_mode:
            voice_mode = False
            speak_replies = False
            print("Switched to typed input.")
            continue
        if command == "/help":
            print(HELP)
            continue
        if command == "/voice":
            voice_mode = True
            speak_replies = True
            print("Voice mode is on. Say 'exit' to quit or 'text mode' to switch.")
            continue
        if command == "/text":
            voice_mode = False
            speak_replies = False
            print("Switched to typed input.")
            continue
        if command == "/speak on":
            speak_replies = True
            print("Spoken replies are on.")
            continue
        if command == "/speak off":
            speak_replies = False
            print("Spoken replies are off.")
            continue
        if command == "/status":
            _print_status(bot)
            continue
        if command == "/train":
            try:
                count = bot.train()
                print(f"Retrained the local model on {count} examples.")
            except (OSError, ValueError) as error:
                print(f"Training failed: {error}")
            continue
        if command == "/remember":
            try:
                saved = bot.remember_last_answer()
            except (OSError, ValueError) as error:
                print(f"Could not save that answer: {error}")
            else:
                if saved:
                    print("Saved the last Gemini answer. Searchbot can now retrieve it offline.")
                else:
                    print("There is no Gemini answer to remember yet.")
            continue
        if command.startswith("/teach "):
            payload = question[len("/teach "):]
            if "=>" not in payload:
                print("Usage: /teach <question> => <answer>")
                continue
            taught_question, taught_answer = payload.split("=>", 1)
            try:
                count = bot.teach(taught_question, taught_answer)
            except (OSError, ValueError) as error:
                print(f"Could not teach Searchbot: {error}")
            else:
                print(f"Saved locally. Knowledge entries: {count}. Search index updated automatically.")
            continue
        if command.startswith("/research "):
            query = question.split(maxsplit=1)[1].strip()
            if query:
                _print_answer(bot, query, force_research=True, speak_replies=speak_replies)
            else:
                print("Usage: /research <question>")
            continue

        _print_answer(bot, question, speak_replies=speak_replies)

    print("Goodbye.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="searchbot",
        description="An offline-first local chatbot with Google/Gemini browser fallback.",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="start chat with microphone input and spoken replies",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="retrain the local model and exit (alias for 'train')",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("chat", help="start interactive chat")
    subparsers.add_parser("train", help="train the local model from its examples")
    ask_parser = subparsers.add_parser("ask", help="answer one question")
    ask_parser.add_argument("query", nargs="+")
    research_parser = subparsers.add_parser(
        "research",
        help="force Google research and ask Gemini in Chrome",
    )
    research_parser.add_argument("query", nargs="+")
    teach_parser = subparsers.add_parser(
        "teach",
        help="save a question and answer in local knowledge",
    )
    teach_parser.add_argument("--question", required=True)
    teach_parser.add_argument("--answer", required=True)

    args = parser.parse_args(argv)
    bot = SearchBot()
    try:
        if args.train or args.command == "train":
            count = bot.train()
            print(f"Trained on {count} local examples.")
            return 0
        if args.command == "teach":
            count = bot.teach(args.question, args.answer)
            print(f"Saved locally. Knowledge entries: {count}.")
            return 0
        if args.command in ("ask", "research"):
            question = " ".join(args.query)
            _print_answer(
                bot,
                question,
                force_research=args.command == "research",
            )
            return 0
        _chat(bot, voice_mode=args.voice)
        return 0
    finally:
        bot.close()


if __name__ == "__main__":
    raise SystemExit(main())
